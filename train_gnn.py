"""
Milestone 4: Graph Neural Network (PyTorch Geometric) for Fraud Ring Detection
Builds an entity graph connecting Accounts, Devices, and Cards.
"""
import os
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
import pandas as pd


class FraudRingGNN(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        return torch.sigmoid(x).squeeze(-1)


def build_transaction_graph(df: pd.DataFrame) -> Data:
    """Constructs bipartite edges between users, devices, and cards."""
    users = {u: i for i, u in enumerate(df["user_id"].unique())}
    offset_dev = len(users)
    devices = {d: i + offset_dev for i, d in enumerate(df["device_id"].unique())}
    offset_card = offset_dev + len(devices)
    cards = {c: i + offset_card for i, c in enumerate(df["card_id"].unique())}

    num_nodes = offset_card + len(cards)
    edges = []

    for _, row in df.iterrows():
        u_idx = users[row["user_id"]]
        d_idx = devices[row["device_id"]]
        c_idx = cards[row["card_id"]]
        edges.extend([[u_idx, d_idx], [d_idx, u_idx], [u_idx, c_idx], [c_idx, u_idx]])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    x = torch.randn((num_nodes, 8), dtype=torch.float)

    y = torch.zeros(num_nodes, dtype=torch.float)
    fraud_users = df[df["is_fraud"] == 1]["user_id"].unique()
    for fu in fraud_users:
        y[users[fu]] = 1.0

    return Data(x=x, edge_index=edge_index, y=y)


def train_gnn(df: pd.DataFrame, epochs: int = 50) -> FraudRingGNN:
    graph_data = build_transaction_graph(df)
    model = FraudRingGNN(in_channels=graph_data.num_node_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        out = model(graph_data.x, graph_data.edge_index)
        loss = F.binary_cross_entropy(out, graph_data.y)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            print(f"Epoch {epoch:02d} | GNN Loss: {loss.item():.4f}")

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/gnn_fraud.pt")
    return model


if __name__ == "__main__":
    from notebooks.01_eda_and_baseline import generate_synthetic_sample
    train_gnn(generate_synthetic_sample(5000))
