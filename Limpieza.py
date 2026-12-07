"""
Trabajo de Fin de Máster (UNIR)
Detección de patrones de comportamiento atípico en la contratación pública
ecuatoriana en Subasta Inversa Electrónica (SIE, 2015-2025) mediante GNN.

Pipeline reproducible:
  - Fase 1: Lectura y limpieza ETL de archivos OCDS
  - Fase 2: Modelado de red bipartita, caracterización global y centralidades
  - Fase 3: Ingeniería de características y conversión a PyTorch Geometric
  - Fase 4: Entrenamiento GAE y análisis de sensibilidad de hiperparámetros
  - Fase 5: Detección de anomalías (Isolation Forest), clustering (K-Means) y PCA
  - Fase 6: Exportación de tablas, métricas y gráficos listos para la memoria
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import approximation as nx_approx
import matplotlib.pyplot as plt

import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GAE
from torch_geometric.utils import negative_sampling

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ==========================================
# CONFIGURACIÓN GLOBAL Y REPRODUCIBILIDAD
# ==========================================
SEED = 42
OUTPUT_DIR = "resultados_tfm"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Dispositivo de cómputo: {device}")


# ==========================================
# FASE 1: LECTURA Y LIMPIEZA DE DATOS OCDS
# ==========================================
print("\n--- FASE 1: Leyendo y limpiando archivos OCDS ---")


def load_and_clean_data(file_name):
    try:
        df = pd.read_csv(file_name, low_memory=False)
        if "ocid" in df.columns:
            df.dropna(subset=["ocid"], inplace=True)
        if "id" in df.columns:
            df.dropna(subset=["id"], inplace=True)

        date_columns = [col for col in df.columns if "date" in col.lower()]
        for col in date_columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

        string_columns = df.select_dtypes(include=["object"]).columns
        for col in string_columns:
            if col not in date_columns:
                df[col] = df[col].where(df[col].notna(), np.nan)
                mask = df[col].notna()
                df.loc[mask, col] = (
                    df.loc[mask, col].astype(str).str.lower().str.strip()
                )

        df.drop_duplicates(inplace=True)
        return df
    except Exception as e:
        print(f"Error procesando {file_name}: {e}")
        return None


all_files = os.listdir(".")
csv_files = sorted(
    [
        f
        for f in all_files
        if f.endswith(".csv")
        and "subasta_inversa_electronica" in f
        and not f.startswith("resultados_")
    ]
)

cleaned_dataframes = {}
for file in csv_files:
    cleaned_df = load_and_clean_data(file)
    if cleaned_df is not None:
        cleaned_dataframes[file] = cleaned_df

df_tender_list = [df for name, df in cleaned_dataframes.items() if "tender" in name]
df_awards_list = [df for name, df in cleaned_dataframes.items() if "awards" in name]
df_suppliers_list = [
    df for name, df in cleaned_dataframes.items() if "suppliers" in name
]

if not (df_tender_list and df_awards_list and df_suppliers_list):
    raise FileNotFoundError(
        "Faltan archivos CSV de tender, awards o suppliers en el directorio actual."
    )

# ==========================================
# FASE 2: CONSOLIDACIÓN Y RED BIPARTITA
# ==========================================
print("\n--- FASE 2: Consolidación histórica y modelado de red bipartita ---")

df_tender_all = pd.concat(df_tender_list, ignore_index=True)
df_awards_all = pd.concat(df_awards_list, ignore_index=True)
df_suppliers_all = pd.concat(df_suppliers_list, ignore_index=True)

tender_nodes = df_tender_all[
    ["ocid", "procuringEntity_id", "procuringEntity_name"]
].copy()
awards_edges = df_awards_all[
    ["ocid", "id", "amount", "contractPeriod_durationInDays"]
].copy()
awards_edges.rename(columns={"id": "award_id"}, inplace=True)

suppliers_nodes = df_suppliers_all[["ocid", "award_id", "id", "name"]].copy()
suppliers_nodes.rename(
    columns={"id": "supplier_id", "name": "supplier_name"}, inplace=True
)

edge_list_temp = pd.merge(
    suppliers_nodes, awards_edges, on=["ocid", "award_id"], how="inner"
)
edge_list_final = pd.merge(edge_list_temp, tender_nodes, on="ocid", how="inner")

# Limpieza estricta de identificadores y montos
edge_list_final.dropna(subset=["procuringEntity_id", "supplier_id"], inplace=True)
edge_list_final = edge_list_final[
    ~edge_list_final["procuringEntity_id"].isin(["", "nan", "none"])
    & ~edge_list_final["supplier_id"].isin(["", "nan", "none"])
]
edge_list_final["amount"] = (
    pd.to_numeric(edge_list_final["amount"], errors="coerce").fillna(0.0).clip(lower=0.0)
)
edge_list_final["contractPeriod_durationInDays"] = pd.to_numeric(
    edge_list_final["contractPeriod_durationInDays"], errors="coerce"
).fillna(0.0)

# Construcción del multigrafo dirigido (contratos individuales) y grafo simple ponderado
G_multi = nx.MultiDiGraph()
G_simple = nx.DiGraph()

for _, row in edge_list_final.iterrows():
    raw_buyer = str(row["procuringEntity_id"])
    raw_supplier = str(row["supplier_id"])
    buyer_node = f"B_{raw_buyer}"
    supplier_node = f"S_{raw_supplier}"
    monto = float(row["amount"])

    if not G_multi.has_node(buyer_node):
        G_multi.add_node(
            buyer_node,
            tipo="buyer",
            bipartite=1,
            raw_id=raw_buyer,
            name=str(row["procuringEntity_name"]),
        )
        G_simple.add_node(
            buyer_node,
            tipo="buyer",
            bipartite=1,
            raw_id=raw_buyer,
            name=str(row["procuringEntity_name"]),
        )
    if not G_multi.has_node(supplier_node):
        G_multi.add_node(
            supplier_node,
            tipo="supplier",
            bipartite=0,
            raw_id=raw_supplier,
            name=str(row["supplier_name"]),
        )
        G_simple.add_node(
            supplier_node,
            tipo="supplier",
            bipartite=0,
            raw_id=raw_supplier,
            name=str(row["supplier_name"]),
        )

    G_multi.add_edge(supplier_node, buyer_node, amount=monto, ocid=row["ocid"])

    if G_simple.has_edge(supplier_node, buyer_node):
        G_simple[supplier_node][buyer_node]["weight"] += monto
        G_simple[supplier_node][buyer_node]["contracts"] += 1
    else:
        G_simple.add_edge(supplier_node, buyer_node, weight=monto, contracts=1)

# --- CARACTERIZACIÓN COMPLETA DE LA RED BIPARTITA ---
print("Calculando métricas estructurales y centralidades de la red...")

buyers_nodes = [n for n, d in G_simple.nodes(data=True) if d["tipo"] == "buyer"]
suppliers_nodes_set = [
    n for n, d in G_simple.nodes(data=True) if d["tipo"] == "supplier"
]

n_total = G_simple.number_of_nodes()
n_buyers = len(buyers_nodes)
n_suppliers = len(suppliers_nodes_set)
e_multi = G_multi.number_of_edges()
e_simple = G_simple.number_of_edges()

# Densidad bipartita: |E_simple| / (|U| * |V|) y densidad dirigida estándar
density_bipartite = e_simple / (n_buyers * n_suppliers) if (n_buyers * n_suppliers) > 0 else 0.0
density_directed = nx.density(G_simple)

# Grados en el multigrafo (contratos) y en el grafo simple (socios únicos)
multi_in_deg = dict(G_multi.in_degree())
multi_out_deg = dict(G_multi.out_degree())
simple_in_deg = dict(G_simple.in_degree())
simple_out_deg = dict(G_simple.out_degree())

avg_degree_simple = (2 * e_simple) / n_total
avg_contracts_per_buyer = np.mean([multi_in_deg[n] for n in buyers_nodes])
avg_contracts_per_supplier = np.mean([multi_out_deg[n] for n in suppliers_nodes_set])
avg_unique_suppliers_per_buyer = np.mean([simple_in_deg[n] for n in buyers_nodes])
avg_unique_buyers_per_supplier = np.mean([simple_out_deg[n] for n in suppliers_nodes_set])

# Componentes conexas (débiles) y diámetro sobre el componente gigante (GCC)
G_undir = G_simple.to_undirected()
components = sorted(nx.connected_components(G_undir), key=len, reverse=True)
n_components = len(components)
gcc_nodes = components[0]
gcc_size = len(gcc_nodes)
gcc_pct = (gcc_size / n_total) * 100.0
G_gcc = G_undir.subgraph(gcc_nodes).copy()

print(f"Calculando diámetro aproximado sobre el componente gigante ({gcc_size} nodos)...")
approx_diameter_gcc = nx_approx.diameter(G_gcc)

# Medidas de centralidad
print("Calculando PageRank, Centralidad de Vector Propio e Intermediación...")
pagerank_scores = nx.pagerank(G_simple, alpha=0.85, weight="contracts")

try:
    eigenvector_scores = nx.eigenvector_centrality(G_undir, max_iter=1000, tol=1e-4)
except nx.PowerIterationFailedConvergence:
    eigenvector_scores = nx.eigenvector_centrality_numpy(G_undir)

k_pivots = min(300, n_total)
betweenness_scores = nx.betweenness_centrality(
    G_undir, k=k_pivots, normalized=True, seed=SEED
)

# Guardar tabla de caracterización global
metricas_globales = pd.DataFrame(
    [
        {"Metrica": "Total de nodos (|U| + |V|)", "Valor": n_total},
        {"Metrica": "Entidades compradoras (|V|)", "Valor": n_buyers},
        {"Metrica": "Proveedores adjudicados (|U|)", "Valor": n_suppliers},
        {"Metrica": "Total de contratos / aristas multigrafo (|E_multi|)", "Valor": e_multi},
        {"Metrica": "Relaciones únicas proveedor-comprador (|E_simple|)", "Valor": e_simple},
        {"Metrica": "Densidad bipartita (|E_simple| / (|U|*|V|))", "Valor": f"{density_bipartite:.6f}"},
        {"Metrica": "Densidad dirigida estándar", "Valor": f"{density_directed:.6f}"},
        {"Metrica": "Grado promedio (grafo simple no dirigido)", "Valor": f"{avg_degree_simple:.4f}"},
        {"Metrica": "Contratos promedio por comprador", "Valor": f"{avg_contracts_per_buyer:.2f}"},
        {"Metrica": "Contratos promedio por proveedor", "Valor": f"{avg_contracts_per_supplier:.2f}"},
        {"Metrica": "Proveedores únicos promedio por comprador", "Valor": f"{avg_unique_suppliers_per_buyer:.2f}"},
        {"Metrica": "Compradores únicos promedio por proveedor", "Valor": f"{avg_unique_buyers_per_supplier:.2f}"},
        {"Metrica": "Número de componentes conexas", "Valor": n_components},
        {"Metrica": "Nodos en el componente gigante (GCC)", "Valor": gcc_size},
        {"Metrica": "Porcentaje de nodos en el GCC (%)", "Valor": f"{gcc_pct:.2f}%"},
        {"Metrica": "Diámetro aproximado del GCC", "Valor": approx_diameter_gcc},
        {"Metrica": "Pivotes usados en intermediación aproximada (k)", "Valor": k_pivots},
    ]
)
metricas_globales.to_csv(
    os.path.join(OUTPUT_DIR, "caracterizacion_red_bipartita.csv"),
    index=False,
    encoding="utf-8-sig",
)
print("\n=== CARACTERIZACIÓN DE LA RED BIPARTITA ===")
print(metricas_globales.to_string(index=False))

# Calcular montos totales por nodo y tabla completa de nodos
total_amounts = {n: 0.0 for n in G_simple.nodes()}
for u, v, data in G_simple.edges(data=True):
    w = data.get("weight", 0.0)
    total_amounts[u] += w
    total_amounts[v] += w

node_records = []
for n, attrs in G_simple.nodes(data=True):
    node_records.append(
        {
            "Node_Key": n,
            "ID_Entidad": attrs["raw_id"],
            "Nombre_Entidad": attrs["name"],
            "Tipo_Actor": attrs["tipo"].upper(),
            "Contratos_Recibidos_Comprador": multi_in_deg.get(n, 0),
            "Contratos_Ganados_Proveedor": multi_out_deg.get(n, 0),
            "Socios_Unicos": simple_in_deg.get(n, 0) + simple_out_deg.get(n, 0),
            "Monto_Total_USD": round(total_amounts[n], 2),
            "PageRank": pagerank_scores.get(n, 0.0),
            "Centralidad_Eigenvector": eigenvector_scores.get(n, 0.0),
            "Centralidad_Intermediacion": betweenness_scores.get(n, 0.0),
        }
    )

df_nodos = pd.DataFrame(node_records)

# Exportar Top 15 Compradores y Top 15 Proveedores por centralidad
top_compradores = (
    df_nodos[df_nodos["Tipo_Actor"] == "BUYER"]
    .sort_values(by=["PageRank", "Contratos_Recibidos_Comprador"], ascending=False)
    .head(15)
    .drop(columns=["Node_Key"])
)
top_proveedores = (
    df_nodos[df_nodos["Tipo_Actor"] == "SUPPLIER"]
    .sort_values(
        by=["Centralidad_Eigenvector", "Contratos_Ganados_Proveedor"], ascending=False
    )
    .head(15)
    .drop(columns=["Node_Key"])
)

top_compradores.to_csv(
    os.path.join(OUTPUT_DIR, "top15_centralidad_compradores.csv"),
    index=False,
    encoding="utf-8-sig",
)
top_proveedores.to_csv(
    os.path.join(OUTPUT_DIR, "top15_centralidad_proveedores.csv"),
    index=False,
    encoding="utf-8-sig",
)

# --- GRÁFICO 1 (PUNTO 13): DISTRIBUCIÓN DE GRADOS LOG-LOG ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

buyer_degrees = [multi_in_deg[n] for n in buyers_nodes if multi_in_deg[n] > 0]
val_b, cnt_b = np.unique(buyer_degrees, return_counts=True)
axes[0].loglog(val_b, cnt_b, "o", color="royalblue", alpha=0.7, markersize=5)
axes[0].set_title("Distribución de Grados - Compradores (In-Degree)", fontweight="bold")
axes[0].set_xlabel("Número de contratos adjudicados (escala log)")
axes[0].set_ylabel("Frecuencia de entidades (escala log)")
axes[0].grid(True, which="both", linestyle="--", alpha=0.4)

supp_degrees = [multi_out_deg[n] for n in suppliers_nodes_set if multi_out_deg[n] > 0]
val_s, cnt_s = np.unique(supp_degrees, return_counts=True)
axes[1].loglog(val_s, cnt_s, "o", color="darkorange", alpha=0.7, markersize=5)
axes[1].set_title("Distribución de Grados - Proveedores (Out-Degree)", fontweight="bold")
axes[1].set_xlabel("Número de contratos ganados (escala log)")
axes[1].set_ylabel("Frecuencia de proveedores (escala log)")
axes[1].grid(True, which="both", linestyle="--", alpha=0.4)

plt.suptitle(
    "Distribución de Grados de la Red Bipartita SIE (2015-2025)",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "distribucion_grados_loglog.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# --- GRÁFICO 2 (PUNTO 13): SUBGRAFO DE NODOS CON MAYOR CENTRALIDAD ---
top_b_keys = (
    df_nodos[df_nodos["Tipo_Actor"] == "BUYER"]
    .sort_values(by="PageRank", ascending=False)
    .head(15)["Node_Key"]
    .tolist()
)
top_s_keys = (
    df_nodos[df_nodos["Tipo_Actor"] == "SUPPLIER"]
    .sort_values(by="Centralidad_Eigenvector", ascending=False)
    .head(25)["Node_Key"]
    .tolist()
)
sub_nodes = list(set(top_b_keys + top_s_keys))
G_sub = G_simple.subgraph(sub_nodes).copy()

plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G_sub, seed=SEED, k=0.75)

sub_buyers = [n for n in G_sub.nodes() if G_sub.nodes[n]["tipo"] == "buyer"]
sub_suppliers = [n for n in G_sub.nodes() if G_sub.nodes[n]["tipo"] == "supplier"]

buyer_sizes = [300 + 8000 * eigenvector_scores.get(n, 0) for n in sub_buyers]
supplier_sizes = [200 + 8000 * eigenvector_scores.get(n, 0) for n in sub_suppliers]

nx.draw_networkx_edges(G_sub, pos, alpha=0.35, edge_color="gray", arrows=False)
nx.draw_networkx_nodes(
    G_sub,
    pos,
    nodelist=sub_buyers,
    node_color="royalblue",
    node_size=buyer_sizes,
    alpha=0.85,
    label="Entidades Compradoras (Top 15 PageRank)",
)
nx.draw_networkx_nodes(
    G_sub,
    pos,
    nodelist=sub_suppliers,
    node_color="crimson",
    node_size=supplier_sizes,
    alpha=0.85,
    label="Proveedores (Top 25 Vector Propio)",
)

# Etiquetar los 8 nodos más centrales para legibilidad sin saturar
top_labeled = top_b_keys[:5] + top_s_keys[:5]
labels = {
    n: G_sub.nodes[n]["raw_id"][:13] for n in top_labeled if n in G_sub.nodes()
}
nx.draw_networkx_labels(G_sub, pos, labels=labels, font_size=7, font_weight="bold")

plt.title(
    "Subgrafo del Núcleo de Alta Centralidad (Red Bipartita SIE 2015-2025)",
    fontsize=12,
    fontweight="bold",
)
plt.legend(loc="best", frameon=True)
plt.axis("off")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "subgrafo_alta_centralidad.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==========================================
# FASE 3: INGENIERÍA DE CARACTERÍSTICAS Y PYG
# ==========================================
print("\n--- FASE 3: Ingeniería de características y conversión a PyTorch Geometric ---")

node_list = list(G_simple.nodes())
node_mapping = {node: i for i, node in enumerate(node_list)}
reverse_mapping = {i: node for node, i in node_mapping.items()}

feature_names = [
    "in_degree_contratos",
    "out_degree_contratos",
    "log1p_monto_total",
    "pagerank",
    "eigenvector_centrality",
    "betweenness_centrality",
]

x_list = []
for node in node_list:
    x_list.append(
        [
            multi_in_deg.get(node, 0),
            multi_out_deg.get(node, 0),
            np.log1p(total_amounts.get(node, 0.0)),
            pagerank_scores.get(node, 0.0),
            eigenvector_scores.get(node, 0.0),
            betweenness_scores.get(node, 0.0),
        ]
    )

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_list)
x_tensor = torch.tensor(x_scaled, dtype=torch.float).to(device)

# Aristas únicas del grafo simple para estabilidad del Autoencoder de Grafos
src_nodes = [node_mapping[u] for u, v in G_simple.edges()]
dst_nodes = [node_mapping[v] for u, v in G_simple.edges()]
edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long).to(device)

# Grafo no dirigido para el paso de mensajes bidireccional en GCN (captura estructura bipartita)
edge_index_undir = torch.cat([edge_index, edge_index.flip(0)], dim=1)
pyg_data = Data(x=x_tensor, edge_index=edge_index_undir)

print(f"Matriz de características X: {pyg_data.x.shape}")
print(f"Tensor de aristas (bidireccional): {pyg_data.edge_index.shape}")


# ==========================================
# FASE 4: MODELO GAE Y ANÁLISIS DE SENSIBILIDAD
# ==========================================
print("\n--- FASE 4: Entrenamiento GAE y análisis de sensibilidad de hiperparámetros ---")


class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, 2 * out_channels)
        self.conv2 = GCNConv(2 * out_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)


def train_gae(data, out_channels=16, lr=0.01, epochs=100, seed=SEED):
    set_seed(seed)
    encoder = GCNEncoder(data.x.shape[1], out_channels)
    model = GAE(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        z = model.encode(data.x, data.edge_index)
        loss = model.recon_loss(z, data.edge_index)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    model.eval()
    with torch.no_grad():
        z_final = model.encode(data.x, data.edge_index)
        neg_edges = negative_sampling(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=data.edge_index.size(1),
        )
        auc, ap = model.test(z_final, data.edge_index, neg_edges)

    return z_final.cpu().numpy(), loss_history, float(auc), float(ap)


# Modelo Base (dim=16, lr=0.01, epochs=100, contamination=0.02)
print("Entrenando modelo base (dim=16, lr=0.01, epochs=100)...")
z_base, loss_base, auc_base, ap_base = train_gae(
    pyg_data, out_channels=16, lr=0.01, epochs=100
)
iso_base = IsolationForest(contamination=0.02, random_state=SEED)
pred_base = iso_base.fit_predict(z_base)
base_anomaly_set = set(np.where(pred_base == -1)[0])

print(
    f"Modelo Base -> Loss final: {loss_base[-1]:.4f} | AUC: {auc_base:.4f} | AP: {ap_base:.4f}"
)

# Curva de pérdida del modelo base
plt.figure(figsize=(8, 4.5))
plt.plot(range(1, len(loss_base) + 1), loss_base, color="navy", linewidth=2)
plt.title("Evolución de la Pérdida de Reconstrucción del GAE (Modelo Base)", fontweight="bold")
plt.xlabel("Época")
plt.ylabel("Loss de reconstrucción")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "curva_perdida_gae.png"), dpi=300, bbox_inches="tight")
plt.close()

# Matriz de sensibilidad de hiperparámetros (variando un factor a la vez sobre el modelo base)
experimentos = [
    {"Config": "Base", "dim": 16, "lr": 0.01, "epochs": 100, "contamination": 0.02},
    {"Config": "Dimensión baja (d=8)", "dim": 8, "lr": 0.01, "epochs": 100, "contamination": 0.02},
    {"Config": "Dimensión alta (d=32)", "dim": 32, "lr": 0.01, "epochs": 100, "contamination": 0.02},
    {"Config": "LR bajo (0.005)", "dim": 16, "lr": 0.005, "epochs": 100, "contamination": 0.02},
    {"Config": "LR alto (0.05)", "dim": 16, "lr": 0.05, "epochs": 100, "contamination": 0.02},
    {"Config": "Menos épocas (50)", "dim": 16, "lr": 0.01, "epochs": 50, "contamination": 0.02},
    {"Config": "Más épocas (200)", "dim": 16, "lr": 0.01, "epochs": 200, "contamination": 0.02},
    {"Config": "Contaminación 1%", "dim": 16, "lr": 0.01, "epochs": 100, "contamination": 0.01},
    {"Config": "Contaminación 5%", "dim": 16, "lr": 0.01, "epochs": 100, "contamination": 0.05},
]

sensibilidad_rows = []
for exp in experimentos:
    if (
        exp["dim"] == 16
        and exp["lr"] == 0.01
        and exp["epochs"] == 100
    ):
        z_exp, loss_exp, auc_exp, ap_exp = z_base, loss_base[-1], auc_base, ap_base
    else:
        z_exp, lh, auc_exp, ap_exp = train_gae(
            pyg_data,
            out_channels=exp["dim"],
            lr=exp["lr"],
            epochs=exp["epochs"],
        )
        loss_exp = lh[-1]

    iso_exp = IsolationForest(contamination=exp["contamination"], random_state=SEED)
    preds_exp = iso_exp.fit_predict(z_exp)
    anom_set = set(np.where(preds_exp == -1)[0])

    inter = len(base_anomaly_set.intersection(anom_set))
    union = len(base_anomaly_set.union(anom_set))
    jaccard = inter / union if union > 0 else 0.0

    sensibilidad_rows.append(
        {
            "Configuracion": exp["Config"],
            "Embedding_Dim": exp["dim"],
            "Learning_Rate": exp["lr"],
            "Epocas": exp["epochs"],
            "Contaminacion_IF": exp["contamination"],
            "Loss_Final": round(loss_exp, 4),
            "AUC_Reconstruccion": round(auc_exp, 4),
            "AP_Reconstruccion": round(ap_exp, 4),
            "Anomalias_Detectadas": len(anom_set),
            "Pct_Anomalias": round((len(anom_set) / n_total) * 100, 2),
            "Similitud_Jaccard_vs_Base": round(jaccard, 4),
        }
    )

df_sensibilidad = pd.DataFrame(sensibilidad_rows)
df_sensibilidad.to_csv(
    os.path.join(OUTPUT_DIR, "sensibilidad_hiperparametros.csv"),
    index=False,
    encoding="utf-8-sig",
)
print("\n=== ANÁLISIS DE SENSIBILIDAD DE HIPERPARÁMETROS ===")
print(df_sensibilidad.to_string(index=False))


# ==========================================
# FASE 5: CLUSTERING (K-MEANS), ANOMALÍAS Y PCA
# ==========================================
print("\n--- FASE 5: Clustering K-Means, Puntuaciones de Anomalía y PCA ---")

# 5.1 Clustering K-Means sobre embeddings GAE (selección de K por Silhouette)
sil_scores = {}
for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels_k = km.fit_predict(z_base)
    sil = silhouette_score(
        z_base, labels_k, sample_size=min(5000, n_total), random_state=SEED
    )
    sil_scores[k] = sil

best_k = max(sil_scores, key=sil_scores.get)
km_final = KMeans(n_clusters=best_k, random_state=SEED, n_init=10)
clusters_kmeans = km_final.fit_predict(z_base)

print("Índices de Silhouette (K-Means sobre embeddings):")
for k, s in sil_scores.items():
    print(f"  K={k}: Silhouette = {s:.4f}")
print(f"K óptimo seleccionado: {best_k}")

# 5.2 Puntuaciones continuas de anomalía (Isolation Forest)
# decision_function: valores < 0 indican anomalía; cuanto más negativo, más anómalo
decision_scores = iso_base.decision_function(z_base)
anomaly_intensity = -decision_scores  # Mayor valor = mayor grado de anomalía

# 5.3 Explicabilidad global (modelo surrogado para importancia de atributos originales)
rf_surrogate = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=SEED, n_jobs=-1)
rf_surrogate.fit(x_scaled, anomaly_intensity)
df_importancia = pd.DataFrame(
    {
        "Caracteristica": feature_names,
        "Importancia_Relativa": np.round(rf_surrogate.feature_importances_, 4),
    }
).sort_values(by="Importancia_Relativa", ascending=False)
df_importancia.to_csv(
    os.path.join(OUTPUT_DIR, "importancia_caracteristicas_surrogado.csv"),
    index=False,
    encoding="utf-8-sig",
)
print("\n=== IMPORTANCIA DE VARIABLES EN LA PUNTUACIÓN DE ANOMALÍA ===")
print(df_importancia.to_string(index=False))

# 5.4 Gráfico de distribución de puntuaciones de anomalía (Punto 16)
plt.figure(figsize=(9, 5))
plt.hist(
    decision_scores[pred_base == 1],
    bins=60,
    color="dodgerblue",
    alpha=0.7,
    label="Comportamiento Normal (score >= 0)",
)
plt.hist(
    decision_scores[pred_base == -1],
    bins=30,
    color="crimson",
    alpha=0.85,
    label="Anomalía Estadística (score < 0)",
)
plt.axvline(0.0, color="black", linestyle="--", linewidth=1.5, label="Umbral de decisión (0.0)")
plt.title("Distribución de Puntuaciones de Anomalía (Isolation Forest sobre Embeddings GAE)", fontweight="bold")
plt.xlabel("Puntuación de función de decisión (valores negativos indican mayor anomalía)")
plt.ylabel("Frecuencia de entidades")
plt.legend(loc="upper left")
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "distribucion_puntuaciones_anomalia.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# 5.5 PCA corregido con porcentaje de varianza explicada (Punto 17)
pca = PCA(n_components=2, random_state=SEED)
z_pca = pca.fit_transform(z_base)
var_exp = pca.explained_variance_ratio_ * 100.0
print(
    f"\nVarianza explicada PCA -> CP1: {var_exp[0]:.2f}% | CP2: {var_exp[1]:.2f}% | Acumulada: {var_exp.sum():.2f}%"
)

# Figura 2 corregida: Anomalías en el espacio PCA
plt.figure(figsize=(10, 6))
plt.scatter(
    z_pca[pred_base == 1, 0],
    z_pca[pred_base == 1, 1],
    c="dodgerblue",
    alpha=0.35,
    s=14,
    label="Comportamiento Normal",
)
plt.scatter(
    z_pca[pred_base == -1, 0],
    z_pca[pred_base == -1, 1],
    c="crimson",
    alpha=0.8,
    s=35,
    label="Anomalía Estadística / Indicio de Riesgo",
)
plt.title(
    "Proyección PCA de Embeddings GAE y Detección de Anomalías (SIE 2015-2025)",
    fontsize=12,
    fontweight="bold",
)
plt.xlabel(f"Componente Principal 1 ({var_exp[0]:.2f}% de varianza explicada)", fontsize=10)
plt.ylabel(f"Componente Principal 2 ({var_exp[1]:.2f}% de varianza explicada)", fontsize=10)
plt.legend(loc="upper right")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "anomalias_contratacion_publica_pca.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()

# Gráfico complementario: Clústeres K-Means en el espacio PCA
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    z_pca[:, 0], z_pca[:, 1], c=clusters_kmeans, cmap="tab10", alpha=0.55, s=16
)
plt.title(
    f"Agrupamiento K-Means (K={best_k}) sobre Embeddings GAE proyectados con PCA",
    fontsize=12,
    fontweight="bold",
)
plt.xlabel(f"Componente Principal 1 ({var_exp[0]:.2f}% de varianza explicada)", fontsize=10)
plt.ylabel(f"Componente Principal 2 ({var_exp[1]:.2f}% de varianza explicada)", fontsize=10)
plt.colorbar(scatter, label="Clúster asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "clusters_kmeans_pca.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==========================================
# FASE 6: EXPORTACIÓN DETALLADA Y RESUMEN
# ==========================================
print("\n--- FASE 6: Exportando resultados detallados y estadísticas descriptivas ---")

p95_in = np.percentile([multi_in_deg[n] for n in buyers_nodes], 95)
p95_out = np.percentile([multi_out_deg[n] for n in suppliers_nodes_set], 95)
p95_monto = np.percentile(list(total_amounts.values()), 95)

nodos_anomalos_indices = np.where(pred_base == -1)[0]
resultados_anomalias = []

for idx in nodos_anomalos_indices:
    node_key = reverse_mapping[idx]
    attrs = G_simple.nodes[node_key]
    tipo = attrs["tipo"]
    in_deg = multi_in_deg.get(node_key, 0)
    out_deg = multi_out_deg.get(node_key, 0)
    monto_total = total_amounts.get(node_key, 0.0)

    razones = []
    if tipo == "supplier" and out_deg > p95_out:
        razones.append("Concentración atípica de adjudicaciones ganadas (> P95 proveedores)")
    if tipo == "buyer" and in_deg > p95_in:
        razones.append("Alta concentración relacional de compras (> P95 compradores)")
    if monto_total > p95_monto:
        razones.append("Volumen económico transaccionado excepcionalmente alto (> P95 global)")
    if not razones:
        razones.append("Desviación topológica en el espacio latente GAE")

    resultados_anomalias.append(
        {
            "ID_Entidad": attrs["raw_id"],
            "Nombre_Entidad": attrs["name"],
            "Tipo_Actor": tipo.upper(),
            "Cluster_KMeans": int(clusters_kmeans[idx]),
            "Decision_Score_IF": round(float(decision_scores[idx]), 5),
            "Contratos_Recibidos_Comprador": in_deg,
            "Contratos_Ganados_Proveedor": out_deg,
            "Socios_Unicos": simple_in_deg.get(node_key, 0) + simple_out_deg.get(node_key, 0),
            "Monto_Total_USD": round(monto_total, 2),
            "PageRank": round(pagerank_scores.get(node_key, 0.0), 6),
            "Centralidad_Eigenvector": round(eigenvector_scores.get(node_key, 0.0), 6),
            "Centralidad_Intermediacion": round(betweenness_scores.get(node_key, 0.0), 6),
            "Razon_Principal_Anomalia": " | ".join(razones),
        }
    )

df_resultados = pd.DataFrame(resultados_anomalias).sort_values(
    by="Decision_Score_IF", ascending=True
)
df_resultados.to_csv(
    os.path.join(OUTPUT_DIR, "resultados_anomalias_sie.csv"),
    index=False,
    encoding="utf-8-sig",
)

# Resumen estadístico de puntuaciones y anomalías (Punto 16)
n_anom = len(df_resultados)
pct_anom = (n_anom / n_total) * 100.0
n_anom_buyers = (df_resultados["Tipo_Actor"] == "BUYER").sum()
n_anom_suppliers = (df_resultados["Tipo_Actor"] == "SUPPLIER").sum()

resumen_anomalias = pd.DataFrame(
    [
        {"Indicador": "Total de nodos evaluados", "Valor": n_total},
        {"Indicador": "Total de anomalías detectadas", "Valor": n_anom},
        {"Indicador": "Porcentaje de anomalías sobre el total (%)", "Valor": f"{pct_anom:.2f}%"},
        {"Indicador": "Anomalías en compradores (cantidad y % de compradores)", "Valor": f"{n_anom_buyers} ({(n_anom_buyers/n_buyers)*100:.2f}%)"},
        {"Indicador": "Anomalías en proveedores (cantidad y % de proveedores)", "Valor": f"{n_anom_suppliers} ({(n_anom_suppliers/n_suppliers)*100:.2f}%)"},
        {"Indicador": "Monto total asociado a entidades anómalas (USD)", "Valor": f"{df_resultados['Monto_Total_USD'].sum():,.2f}"},
        {"Indicador": "Score IF - Media (Normales)", "Valor": f"{decision_scores[pred_base == 1].mean():.4f}"},
        {"Indicador": "Score IF - Desviación estándar (Normales)", "Valor": f"{decision_scores[pred_base == 1].std():.4f}"},
        {"Indicador": "Score IF - Media (Anómalos)", "Valor": f"{decision_scores[pred_base == -1].mean():.4f}"},
        {"Indicador": "Score IF - Desviación estándar (Anómalos)", "Valor": f"{decision_scores[pred_base == -1].std():.4f}"},
        {"Indicador": "Score IF - Mínimo (más anómalo)", "Valor": f"{decision_scores.min():.4f}"},
        {"Indicador": "Score IF - Máximo (más normal)", "Valor": f"{decision_scores.max():.4f}"},
        {"Indicador": "Varianza explicada PCA CP1 (%)", "Valor": f"{var_exp[0]:.2f}%"},
        {"Indicador": "Varianza explicada PCA CP2 (%)", "Valor": f"{var_exp[1]:.2f}%"},
        {"Indicador": "Varianza explicada acumulada PCA (%)", "Valor": f"{var_exp.sum():.2f}%"},
    ]
)
resumen_anomalias.to_csv(
    os.path.join(OUTPUT_DIR, "resumen_estadistico_anomalias.csv"),
    index=False,
    encoding="utf-8-sig",
)

print("\n=== RESUMEN ESTADÍSTICO DE ANOMALÍAS ===")
print(resumen_anomalias.to_string(index=False))

print("\n=== DISTRIBUCIÓN POR MOTIVO PRINCIPAL ===")
print(df_resultados["Razon_Principal_Anomalia"].value_counts().to_string())

print(f"\n¡Proceso completado! Todos los archivos se han guardado en la carpeta '{OUTPUT_DIR}/'.")
