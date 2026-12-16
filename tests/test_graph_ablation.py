import contextlib
import io
import unittest

import numpy as np

from graph_ablation import GraphScorer, build_misclassification_graph, run_graph_ablation, torch


class GraphAblationTests(unittest.TestCase):
    def test_graph_uses_directed_error_rates_and_separate_self_loops(self):
        labels = [0, 0, 0, 1, 1, 1]
        predictions = [0, 1, 1, 1, 1, 0]
        adjacency, counts = build_misclassification_graph(
            labels, predictions, class_count=2, edge_weight=3
        )
        np.testing.assert_array_equal(counts, [[1, 2], [1, 2]])
        np.testing.assert_allclose(adjacency, [[1 / 3, 2 / 3], [1 / 2, 1 / 2]])
        np.testing.assert_allclose(adjacency.sum(axis=1), [1, 1])

    def test_graph_rejects_missing_classes(self):
        with self.assertRaisesRegex(ValueError, "every class"):
            build_misclassification_graph([0], [0], class_count=2)

    def test_batched_scoring_matches_original_per_sample_formula(self):
        generator = torch.Generator().manual_seed(7)
        embeddings = torch.randn(3, 4, generator=generator)
        classes = torch.randn(2, 4, generator=generator)
        adjacency = torch.tensor([[0.8, 0.2], [0.1, 0.9]])
        weights = torch.randn(8, 8, generator=generator)
        model = GraphScorer(adjacency, weights)
        actual = model(embeddings, classes)
        expected = []
        for embedding in embeddings:
            nodes = torch.cat((classes, embedding.unsqueeze(0).expand(2, -1)), dim=1)
            nodes = torch.nn.functional.normalize(nodes, p=2, dim=1)
            output = adjacency @ nodes @ weights
            expected.append(
                (classes * output[:, :4]).sum(dim=1)
                + (embedding.unsqueeze(0) * output[:, 4:]).sum(dim=1)
            )
        torch.testing.assert_close(actual, torch.stack(expected))

    def test_matched_variants_agree_when_graph_is_identity(self):
        labels = torch.arange(200) % 2
        data = torch.nn.functional.one_hot(labels, num_classes=2).float()
        dataset = torch.utils.data.TensorDataset(data, labels)
        cnn = torch.nn.Module()
        cnn.fc2 = torch.nn.Linear(2, 2, bias=False)
        cnn.forward = cnn.fc2.forward
        with torch.no_grad():
            cnn.fc2.weight.copy_(torch.eye(2))
        original_weights = cnn.fc2.weight.detach().clone()
        with contextlib.redirect_stdout(io.StringIO()):
            results, selected, cnn_accuracy, _ = run_graph_ablation(
                cnn, torch.nn.Identity(), dataset, range(80), range(80, 160),
                torch.utils.data.Subset(dataset, range(160, 200)),
                epochs=2, batch_size=16,
            )
        self.assertEqual(results["identity"], results["normalized"])
        self.assertEqual(selected, "identity")
        self.assertEqual(cnn_accuracy, 1.0)
        torch.testing.assert_close(cnn.fc2.weight, original_weights)


if __name__ == "__main__":
    unittest.main()
