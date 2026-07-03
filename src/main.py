from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.ensemble import IsolationForest

Path("results").mkdir(exist_ok=True)

G = nx.barabasi_albert_graph(150, 2, seed=42)
# Add suspicious high-degree nodes
for suspicious in range(150, 155):
    G.add_node(suspicious)
    for target in range(0, 80, 4):
        G.add_edge(suspicious, target)

features = []
for node in G.nodes():
    features.append({
        "node": node,
        "degree": G.degree[node],
        "clustering": nx.clustering(G, node),
        "pagerank": nx.pagerank(G)[node]
    })

df = pd.DataFrame(features)
X = df[["degree", "clustering", "pagerank"]].to_numpy()
detector = IsolationForest(contamination=0.05, random_state=42)
df["anomaly"] = detector.fit_predict(X) == -1
df.to_csv("results/graph_node_anomalies.csv", index=False)

pos = nx.spring_layout(G, seed=42)
colors = ["red" if df.loc[df["node"] == n, "anomaly"].iloc[0] else "blue" for n in G.nodes()]
plt.figure(figsize=(8,6))
nx.draw_networkx_nodes(G, pos, node_size=45, node_color=colors, alpha=0.8)
nx.draw_networkx_edges(G, pos, alpha=0.2)
plt.title("Graph anomaly detection")
plt.axis("off")
plt.tight_layout()
plt.savefig("results/graph_anomalies.png", dpi=180)
plt.close()

print(df.sort_values("degree", ascending=False).head(10))
