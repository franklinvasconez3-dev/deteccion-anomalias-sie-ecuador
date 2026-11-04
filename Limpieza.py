import pandas as pd
import os
import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, GAE
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# ==========================================
# FASE 1: LECTURA Y LIMPIEZA DE DATOS OCDS
# ==========================================
print("--- FASE 1: Leyendo y limpiando archivos OCDS ---")
def load_and_clean_data(file_name):
    try:
        df = pd.read_csv(file_name)
        if 'ocid' in df.columns:
            df.dropna(subset=['ocid'], inplace=True)
        if 'id' in df.columns:
            df.dropna(subset=['id'], inplace=True)
            
        date_columns = [col for col in df.columns if 'date' in col.lower() or 'Date' in col]
        for col in date_columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

        string_columns = df.select_dtypes(include=['object']).columns
        for col in string_columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

        df.drop_duplicates(inplace=True)
        return df
    except Exception as e:
        print(f"Error procesando {file_name}: {e}")
        return None

all_files = os.listdir('.')
csv_files = [f for f in all_files if f.endswith('.csv') and 'subasta_inversa_electronica' in f]

cleaned_dataframes = {}
for file in csv_files:
    cleaned_df = load_and_clean_data(file)
    if cleaned_df is not None:
        cleaned_dataframes[file] = cleaned_df


# ==========================================
# FASE 2: CONSOLIDACIÓN HISTÓRICA (2015-2025)
# ==========================================
print("\n--- FASE 2: Unificando datos del periodo completo y modelado de red ---")
df_tender_list = [df for name, df in cleaned_dataframes.items() if 'tender' in name]
df_awards_list = [df for name, df in cleaned_dataframes.items() if 'awards' in name]
df_suppliers_list = [df for name, df in cleaned_dataframes.items() if 'suppliers' in name]

if df_tender_list and df_awards_list and df_suppliers_list:
    df_tender_all = pd.concat(df_tender_list, ignore_index=True)
    df_awards_all = pd.concat(df_awards_list, ignore_index=True)
    df_suppliers_all = pd.concat(df_suppliers_list, ignore_index=True)
    
    tender_nodes = df_tender_all[['ocid', 'procuringEntity_id', 'procuringEntity_name']].copy()
    awards_edges = df_awards_all[['ocid', 'id', 'amount', 'contractPeriod_durationInDays']].copy()
    awards_edges.rename(columns={'id': 'award_id'}, inplace=True)
    suppliers_nodes = df_suppliers_all[['ocid', 'award_id', 'id', 'name']].copy()
    suppliers_nodes.rename(columns={'id': 'supplier_id', 'name': 'supplier_name'}, inplace=True)

    edge_list_temp = pd.merge(suppliers_nodes, awards_edges, on=['ocid', 'award_id'], how='inner')
    edge_list_final = pd.merge(edge_list_temp, tender_nodes, on='ocid', how='inner')
    
    edge_list_final['amount'] = pd.to_numeric(edge_list_final['amount'], errors='coerce').fillna(0)
    
    G = nx.MultiDiGraph()
    for index, row in edge_list_final.iterrows():
        comprador = str(row['procuringEntity_id'])
        proveedor = str(row['supplier_id'])
        
        if not G.has_node(comprador):
            G.add_node(comprador, tipo='buyer')
        if not G.has_node(proveedor):
            G.add_node(proveedor, tipo='supplier')
            
        G.add_edge(proveedor, comprador, amount=row['amount'])

    print(f"Total de Nodos: {G.number_of_nodes()}")
    print(f"Total de Aristas: {G.number_of_edges()}")

    # ==========================================
    # FASE 3: INGENIERÍA DE CARACTERÍSTICAS Y PYG
    # ==========================================
    print("\n--- FASE 3.1: Ingeniería de características y conversión a PyTorch Geometric ---")
    
    node_mapping = {node: i for i, node in enumerate(G.nodes())}
    node_features = {node: {'in_degree': 0, 'out_degree': 0, 'total_amount': 0.0} for node in G.nodes()}

    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())

    for node in G.nodes():
        node_features[node]['in_degree'] = in_degrees.get(node, 0)
        node_features[node]['out_degree'] = out_degrees.get(node, 0)

    for u, v, data in G.edges(data=True):
        monto = data.get('amount', 0.0)
        node_features[u]['total_amount'] += monto
        node_features[v]['total_amount'] += monto

    x_list = []
    for node in G.nodes():
        features = [
            node_features[node]['in_degree'],
            node_features[node]['out_degree'],
            np.log1p(node_features[node]['total_amount']) 
        ]
        x_list.append(features)

    # Normalización de variables para estabilizar el entrenamiento GNN
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_list)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x_tensor = torch.tensor(x_scaled, dtype=torch.float).to(device)

    source_nodes = []
    target_nodes = []
    edge_weights = []

    for u, v, data in G.edges(data=True):
        source_nodes.append(node_mapping[u])
        target_nodes.append(node_mapping[v])
        edge_weights.append(data.get('amount', 0.0))

    edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long).to(device)
    edge_attr = torch.tensor(edge_weights, dtype=torch.float).view(-1, 1).to(device)

    pyg_data = Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr)

    print(f"Matriz de Nodos (x): {pyg_data.x.shape}")
    print(f"Tensor de Aristas (edge_index): {pyg_data.edge_index.shape}")

    # ==========================================
    # FASE 3.2: ENTRENAMIENTO GAE Y DETECCIÓN
    # ==========================================
    print("\n--- FASE 3.2: Entrenamiento del Autoencoder de Grafos (GAE) ---")
    
    class GCNEncoder(torch.nn.Module):
        def __init__(self, in_channels, out_channels):
            super(GCNEncoder, self).__init__()
            self.conv1 = GCNConv(in_channels, 2 * out_channels)
            self.conv2 = GCNConv(2 * out_channels, out_channels)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            return self.conv2(x, edge_index)

    encoder = GCNEncoder(pyg_data.x.shape[1], 16)
    model = GAE(encoder).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        z = model.encode(pyg_data.x, pyg_data.edge_index)
        loss = model.recon_loss(z, pyg_data.edge_index)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            print(f"Época {epoch + 1:>3} | Loss de reconstrucción: {loss.item():.4f}")

    print("\nEntrenamiento finalizado con éxito.")

    # ==========================================
    # FASE 3.3: EVALUACIÓN, GRÁFICO Y ANOMALÍAS
    # ==========================================
    print("\n--- FASE 3.3: Generación de Gráfico y Detección de Anomalías ---")
    
    model.eval()
    with torch.no_grad():
        z_final = model.encode(pyg_data.x, pyg_data.edge_index).cpu().numpy()

    # Aplicar Isolation Forest (2% de contaminación esperada)
    iso_forest = IsolationForest(contamination=0.02, random_state=42)
    anomalias = iso_forest.fit_predict(z_final)

    nodos_anomalos_indices = np.where(anomalias == -1)[0]
    print(f"Total de entidades marcadas con comportamiento atípico: {len(nodos_anomalos_indices)}")

    # Reducción de dimensionalidad con PCA para visualización 2D
    pca = PCA(n_components=2)
    z_pca = pca.fit_transform(z_final)

    # Generación y guardado del gráfico
    plt.figure(figsize=(10, 6))
    plt.scatter(z_pca[anomalias == 1, 0], z_pca[anomalias == 1, 1], c='dodgerblue', alpha=0.4, s=15, label='Comportamiento Normal')
    plt.scatter(z_pca[anomalias == -1, 0], z_pca[anomalias == -1, 1], c='crimson', alpha=0.8, s=40, label='Anomalía / Colusión Potencial')
    
    plt.title('Detección de Patrones Atípicos en Subasta Inversa Electrónica (GAE + PCA)', fontsize=12, fontweight='bold')
    plt.xlabel('Componente Principal 1 (Estructura Topológica)', fontsize=10)
    plt.ylabel('Componente Principal 2 (Atributos Económicos)', fontsize=10)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    output_image = 'anomalias_contratacion_publica.png'
    plt.savefig(output_image, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Gráfico guardado exitosamente como '{output_image}' en tu directorio.")

# ==========================================
    # FASE 4: EXPORTACIÓN DE RESULTADOS Y RAZONES
    # ==========================================
    print("\n--- FASE 4: Exportando resultados detallados con justificación ---")
    
    reverse_mapping = {v: k for k, v in node_mapping.items()}
    resultados_anomalias = []
    
    # 1. Calcular percentiles 95 del mercado general para establecer umbrales de comparación
    todos_in_deg = [node_features[n]['in_degree'] for n in G.nodes()]
    todos_out_deg = [node_features[n]['out_degree'] for n in G.nodes()]
    todos_montos = [node_features[n]['total_amount'] for n in G.nodes()]
    
    p95_in = np.percentile(todos_in_deg, 95)
    p95_out = np.percentile(todos_out_deg, 95)
    p95_monto = np.percentile(todos_montos, 95)
    
    # 2. Recorrer todos los índices detectados como anomalía (-1)
    for idx in nodos_anomalos_indices:
        id_actor = reverse_mapping[idx]
        tipo = G.nodes[id_actor]['tipo']
        
        in_deg = node_features[id_actor]['in_degree']
        out_deg = node_features[id_actor]['out_degree']
        monto_total = node_features[id_actor]['total_amount']
        
        # 3. Lógica para determinar y redactar la razón de la anomalía
        razones = []
        if tipo == 'supplier' and out_deg > p95_out:
            razones.append("Concentración atípica de adjudicaciones ganadas (Riesgo de monopolio o rotación)")
        if tipo == 'buyer' and in_deg > p95_in:
            razones.append("Alta concentración relacional de compras (Riesgo de clientelismo)")
        if monto_total > p95_monto:
            razones.append("Volumen económico transaccionado excepcionalmente alto frente a la media")
            
        # Si no supera los umbrales simples, la anomalía radica en la estructura profunda de la red (GAE)
        if not razones:
            razones.append("Anomalía topológica estructural (Patrón de conexiones atípico en el grafo)")
            
        razon_final = " | ".join(razones)
        
        resultados_anomalias.append({
            'ID_Entidad': id_actor,
            'Tipo_Actor': tipo.upper(),
            'Contratos_Recibidos_Como_Comprador': in_deg,
            'Contratos_Ganados_Como_Proveedor': out_deg,
            'Monto_Total_Transaccionado (USD)': round(monto_total, 2),
            'Razon_Principal_Anomalia': razon_final
        })

    # Convertir a DataFrame y exportar a CSV
    df_resultados = pd.DataFrame(resultados_anomalias)
    archivo_salida = 'resultados_anomalias_sie.csv'
    df_resultados.to_csv(archivo_salida, index=False, encoding='utf-8-sig')
    
    print(f"¡Éxito! Se ha guardado el archivo '{archivo_salida}' con el detalle y las razones interpretadas.")
