"""Compare a normalized misclassification graph with an identity graph."""

import math

import numpy as np
from project_setup import F, nn, torch
from torch.utils.data import DataLoader, Subset


def build_misclassification_graph(labels, predictions, class_count, edge_weight=10.0):
    """Return a directed, row-normalized graph and its confusion counts."""
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.ndim != 1 or labels.shape != predictions.shape:
        raise ValueError("Labels and predictions must be equally sized 1-D arrays.")
    if class_count <= 0 or edge_weight < 0:
        raise ValueError("class_count must be positive and edge_weight nonnegative.")
    if np.any(labels < 0) or np.any(labels >= class_count):
        raise ValueError("Labels must be within the class range.")
    if np.any(predictions < 0) or np.any(predictions >= class_count):
        raise ValueError("Predictions must be within the class range.")

    counts = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(counts, (labels, predictions), 1)
    totals = counts.sum(axis=1)
    if np.any(totals == 0):
        raise ValueError("Graph-building data must include every class.")

    errors = counts.astype(np.float32)
    np.fill_diagonal(errors, 0)
    adjacency = edge_weight * (errors / totals[:, None])
    np.fill_diagonal(adjacency, 1.0)
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    return adjacency.astype(np.float32), counts


class GraphScorer(nn.Module):
    """The notebook's GCN scoring rule, evaluated in batches."""

    def __init__(self, adjacency, initial_weights):
        super().__init__()
        self.register_buffer("adjacency", adjacency.clone())
        self.weights = nn.Parameter(initial_weights.clone())

    def forward(self, embeddings, class_embeddings):
        batch_size = embeddings.size(0)
        class_count, embedding_dim = class_embeddings.shape
        class_nodes = class_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        data_nodes = embeddings.unsqueeze(1).expand(-1, class_count, -1)
        nodes = F.normalize(torch.cat((class_nodes, data_nodes), dim=2), p=2, dim=2)
        output = torch.matmul(self.adjacency, nodes) @ self.weights
        return (
            (class_nodes * output[:, :, :embedding_dim]).sum(dim=2)
            + (data_nodes * output[:, :, embedding_dim:]).sum(dim=2)
        )


def _extract_embeddings(cnn, features, dataset, indices, device, batch_size):
    loader = DataLoader(
        Subset(dataset, list(indices)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(0),
    )
    embeddings, labels, predictions = [], [], []
    with torch.no_grad():
        for images, target in loader:
            images = images.to(device)
            embeddings.append(features(images))
            predictions.append(cnn(images).argmax(dim=1))
            labels.append(target.to(device))
    return torch.cat(embeddings), torch.cat(labels), torch.cat(predictions)


def _evaluate(model, embeddings, labels, class_embeddings, batch_size):
    total_loss = 0.0
    correct = 0
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            batch_labels = labels[start:start + batch_size]
            logits = model(embeddings[start:start + batch_size], class_embeddings)
            total_loss += F.cross_entropy(logits, batch_labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == batch_labels).sum().item()
    return total_loss / len(labels), correct / len(labels)


def run_graph_ablation(
    cnn, features, train_dataset, train_indices, validation_indices, test_dataset,
    *, seed=42, edge_weight=10.0, epochs=10, batch_size=64, learning_rate=0.001,
):
    """Train matched graph variants, select by validation loss, then test one."""
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive.")
    if len(train_indices) == 0 or len(validation_indices) < 2:
        raise ValueError("Training and both validation subsets must be nonempty.")
    if set(train_indices) & set(validation_indices):
        raise ValueError("Training and validation indices must be disjoint.")

    device = next(cnn.parameters()).device
    class_embeddings = cnn.fc2.weight.detach().float()
    class_count, embedding_dim = class_embeddings.shape
    valid_order = np.random.default_rng(seed).permutation(validation_indices)
    graph_indices, selection_indices = np.array_split(valid_order, 2)

    cnn_was_training, features_were_training = cnn.training, features.training
    cnn.eval()
    features.eval()
    try:
        print("Extracting frozen CNN features...")
        train_x, train_y, _ = _extract_embeddings(
            cnn, features, train_dataset, train_indices, device, batch_size
        )
        graph_x, graph_y, graph_predictions = _extract_embeddings(
            cnn, features, train_dataset, graph_indices, device, batch_size
        )
        valid_x, valid_y, valid_predictions = _extract_embeddings(
            cnn, features, train_dataset, selection_indices, device, batch_size
        )
        del graph_x
        adjacency, counts = build_misclassification_graph(
            graph_y.cpu().numpy(), graph_predictions.cpu().numpy(), class_count, edge_weight
        )
        print(
            f"Train: {len(train_y)}; graph: {len(graph_y)}; "
            f"selection: {len(valid_y)}; seed: {seed}"
        )
        print(
            f"Graph errors: {counts.sum() - counts.trace()}; "
            f"edge weight: {edge_weight}; self-loop weight: 1.0"
        )
        print(f"CNN selection accuracy: {(valid_predictions == valid_y).float().mean().item():.2%}")

        generator = torch.Generator().manual_seed(seed)
        dimension = 2 * embedding_dim
        bound = math.sqrt(6.0 / (2 * dimension))
        initial_weights = (2 * torch.rand((dimension, dimension), generator=generator) - 1) * bound
        graphs = {
            "identity": torch.eye(class_count, device=device),
            "normalized": torch.from_numpy(adjacency).to(device),
        }
        results = {}
        models = {}
        for name, graph in graphs.items():
            model = GraphScorer(graph, initial_weights.to(device)).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
            order_generator = torch.Generator().manual_seed(seed)
            best_loss = float("inf")
            best_weights = None
            best_epoch = 0
            for epoch in range(1, epochs + 1):
                model.train()
                order = torch.randperm(len(train_y), generator=order_generator)
                for start in range(0, len(train_y), batch_size):
                    indices = order[start:start + batch_size].to(device)
                    optimizer.zero_grad()
                    logits = model(train_x[indices], class_embeddings)
                    loss = F.cross_entropy(logits, train_y[indices])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                model.eval()
                valid_loss, valid_accuracy = _evaluate(
                    model, valid_x, valid_y, class_embeddings, batch_size
                )
                if not math.isfinite(valid_loss):
                    raise FloatingPointError(f"{name} validation loss is not finite.")
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    best_accuracy = valid_accuracy
                    best_epoch = epoch
                    best_weights = model.weights.detach().clone()
                print(
                    f"{name} epoch {epoch}: validation loss {valid_loss:.4f}, "
                    f"accuracy {valid_accuracy:.2%}"
                )
            if best_weights is None:
                raise RuntimeError(f"No valid checkpoint was selected for {name}.")
            with torch.no_grad():
                model.weights.copy_(best_weights)
            models[name] = model
            results[name] = (best_loss, best_accuracy, best_epoch)
            print(
                f"{name} selected epoch {best_epoch}: "
                f"validation loss {best_loss:.6f}, accuracy {best_accuracy:.2%}"
            )

        selected = min(results, key=lambda name: results[name][0])
        print(f"Selected by validation loss: {selected}")
        test_x, test_y, test_predictions = _extract_embeddings(
            cnn, features, test_dataset, range(len(test_dataset)), device, batch_size
        )
        test_loss, test_accuracy = _evaluate(
            models[selected], test_x, test_y, class_embeddings, batch_size
        )
        cnn_accuracy = (test_predictions == test_y).float().mean().item()
        print(f"CNN test accuracy: {cnn_accuracy:.2%}")
        print(f"{selected} GCN test accuracy: {test_accuracy:.2%} (loss {test_loss:.4f})")
        print(f"GCN minus CNN: {(test_accuracy - cnn_accuracy) * 100:+.2f} percentage points")
        return results, selected, cnn_accuracy, test_accuracy
    finally:
        cnn.train(cnn_was_training)
        features.train(features_were_training)
