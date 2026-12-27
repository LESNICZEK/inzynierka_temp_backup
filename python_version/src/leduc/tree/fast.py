import numpy as np


class FastModel:
    def __init__(self, pipeline, features, alpha=0):
        self.tree_model = pipeline.named_steps["tree"]
        self.classes = self.tree_model.classes_
        self.categorical = []
        self.numeric = []
        processor = pipeline.named_steps["features"]
        if list(processor.feature_names_in_) != list(features):
            raise ValueError("Tree artifact feature order does not match its pipeline")
        for name, transformer, columns in processor.transformers_:
            if name == "remainder":
                if transformer != "drop":
                    raise ValueError("Unsupported tree feature remainder")
                continue
            output = processor.output_indices_[name]
            columns = list(columns)
            if name == "categorical":
                if transformer.handle_unknown != "ignore":
                    raise ValueError("Tree encoder must ignore unknown categories")
                if getattr(transformer, "drop_idx_", None) is not None:
                    raise ValueError("Tree encoder category dropping is unsupported")
                offset = output.start
                for column, categories in zip(columns, transformer.categories_):
                    mapping = {category: offset + index
                               for index, category in enumerate(categories)}
                    self.categorical.append((column, mapping))
                    offset += len(categories)
                if offset != output.stop:
                    raise ValueError("Tree encoder output layout is inconsistent")
            elif name == "numeric":
                self.numeric.extend(zip(columns, range(output.start, output.stop)))
            else:
                raise ValueError(f"Unsupported tree feature transformer: {name}")
        self.feature_count = self.tree_model.n_features_in_
        tree = self.tree_model.tree_
        prior = np.array(tree.value[0, 0], dtype=float, copy=True)
        prior /= prior.sum()
        self.leaf_probabilities = np.zeros(
            (tree.node_count, len(self.classes)), dtype=float)
        for leaf in range(tree.node_count):
            if tree.children_left[leaf] != tree.children_right[leaf]:
                continue
            counts = np.asarray(tree.value[leaf, 0], dtype=float)
            counts = counts / counts.sum() * tree.weighted_n_node_samples[leaf]
            self.leaf_probabilities[leaf] = (
                counts + alpha * prior) / (counts.sum() + alpha)

    def transform(self, row):
        values = np.zeros(self.feature_count, dtype=float)
        for column, mapping in self.categorical:
            index = mapping.get(row[column])
            if index is not None:
                values[index] = 1.0
        for column, index in self.numeric:
            values[index] = row[column]
        return values.reshape(1, -1)

    def probabilities(self, row):
        leaf = self.tree_model.apply(self.transform(row))[0]
        return self.leaf_probabilities[leaf].copy()
