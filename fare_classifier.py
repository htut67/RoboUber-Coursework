import csv
import numpy as np
from collections import Counter, defaultdict
class FareClassifier:
    def __init__(self, filename ="faretypes.csv"):
        self.features = []
        self.labels = []
        self.max_costs = []
        self.price_limits = defaultdict(list)
        self.k = 5

        with open(filename, newline="") as file:
            reader = csv.DictReader(file)

            for row in reader:
                try:
                    if row["FareType"] == "FareType":
                        continue

                    coordinates = [
                        float(row["originX"]),
                        float(row["originY"]),
                        float(row["destX"]),
                        float(row["destY"]),
                    ]
                    fare_type = row["FareType"]
                    max_cost = float(row["MaxCost"])
                    self.features.append(coordinates)
                    self.labels.append(fare_type)
                    self.max_costs.append(max_cost)

                except (ValueError, KeyError):
                    continue

        self.features = np.array(self.features, dtype = float)
        self.labels = np.array(self.labels)
        self.max_costs = np.array(self.max_costs, dtype= float)

        rng = np.random.default_rng(42)
        train_idx = []
        val_idx = []
        test_idx = []

        for fare_type in np.unique(self.labels):
            idx = np.where(self.labels == fare_type)[0]
            rng.shuffle(idx)

            train_end = int(len(idx)*0.70)
            val_end = int(len(idx)* 0.85)
            train_idx.extend(idx[:train_end])
            val_idx.extend(idx[train_end:val_end])
            test_idx.extend(idx[val_end:])

        self.train_indices = np.array(train_idx)
        self.validation_indices = np.array(val_idx)
        self.test_indices = np.array(test_idx)

        self.mean = self.features[self.train_indices].mean(axis = 0)
        self.std = self.features[self.train_indices].std(axis = 0)
        self.std[self.std == 0] = 1

        self.scaled_features = (self.features - self.mean) / self.std

        self.train_x = self.scaled_features[self.train_indices]
        self.train_y = self.labels[self.train_indices]
        self.price_limits = defaultdict(list)
        for i in self.train_indices:
            if self.max_costs[i] > 0:
                self.price_limits[self.labels[i]].append(self.max_costs[i])
        self.k = self.choose_k()

    def predict(self, coordinates):
        point = (np.array(coordinates, dtype = float)- self.mean) / self.std
        distances = np.sqrt(np.sum((self.train_x - point) ** 2, axis = 1))
        nearest = np.argsort(distances)[:self.k]
        votes = Counter(self.train_y[nearest])
        return votes.most_common(1)[0][0]

    def choose_k(self):
        best_k = 1
        best_accuracy = 0
        val_x = self.scaled_features[self.validation_indices]
        val_y = self.labels[self.validation_indices]
        for k in [1, 3, 5, 7 ,9]:
            correct = 0

            for point, actual in zip(val_x, val_y):
                distances = np.sqrt(np.sum((self.train_x - point) ** 2, axis = 1))
                nearest = np.argsort(distances)[:k]
                prediction = Counter(self.train_y[nearest]).most_common(1)[0][0]

                if prediction == actual:
                    correct += 1

            accuracy = correct / len(val_y)
            print("k =", k, "validation accuracy", accuracy)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_k = k

        return best_k

    def evaluate(self):
        test_y = self.labels[self.test_indices]
        predictions = [self.predict(self.features[i]) for i in self.test_indices]
        accuracy = np.mean(np.array(predictions) == test_y)

        print("Training records: ", len(self.train_indices))
        print("Validation records: ", len(self.validation_indices))
        print("Test records: ", len(self.test_indices))
        print("Selected k: ", self.k)
        print("KNN test accuracy: ", accuracy * 100, "%")

        return accuracy

    def suggested_price(self, fare_type):
        train_prices = self.price_limits[fare_type]
        return float(np.percentile(train_prices, 25))

    
