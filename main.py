import numpy as np
import matplotlib.pyplot as plt

class DataCleaner:
    def __init__(self, data):
        self.data = np.array(data)

    def reduce_range(self, new_min=0, new_max=1):
        min_val = np.min(self.data)
        max_val = np.max(self.data)
        if max_val - min_val == 0:
            return self.data
        self.data = (self.data - min_val) / (max_val - min_val) * (new_max - new_min) + new_min
        return self.data

    def remove_noise(self, multiplier=1.5):
        q1 = np.percentile(self.data, 25)
        q3 = np.percentile(self.data, 75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        self.data = self.data[(self.data >= lower) & (self.data <= upper)]
        return self.data

    def visualize(self, title="Data Visualization"):
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.data, 'o-', markersize=3)
        plt.title("Line Plot")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.hist(self.data, bins='auto', edgecolor='black')
        plt.title("Histogram")
        plt.grid(True, alpha=0.3)

        plt.suptitle(title)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    np.random.seed(42)
    normal = np.random.normal(50, 10, 200)
    outliers = np.array([150, 5, -20, 200])
    test_data = np.concatenate([normal, outliers])

    cleaner = DataCleaner(test_data)
    cleaner.visualize("Original Data")

    cleaner.remove_noise()
    cleaner.visualize("After Removing Noise")

    cleaner.reduce_range(0, 1)
    cleaner.visualize("Cleaned and Normalized Data")