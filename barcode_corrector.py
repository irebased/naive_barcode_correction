import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

class BarcodeCorrector:
    def __init__(self, image_path):
        self.image_path = image_path
        self.original_image = None
        self.gray_image = None
        self.corrected_image = None

    def load_image(self):
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            raise ValueError(f"Could not load image from {self.image_path}")

        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)

        self.height, self.width = self.gray_image.shape
        print(f"Image loaded: {self.width}x{self.height} pixels")

    def get_first_row_hex(self):
        """We only need the first row of the image pixels"""
        first_row = self.gray_image[0, :]
        hex_values = []
        for pixel_value in first_row:
            hex_str = f"{pixel_value:02x}{pixel_value:02x}{pixel_value:02x}"
            hex_values.append(hex_str)

        return hex_values, first_row

    def find_local_extrema(self, pixel_values):
        local_minima = []
        local_maxima = []

        print(f"Detecting extrema")
        window_size = 3

        for i in range(1, len(pixel_values) - 1):
            current = pixel_values[i]

            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(pixel_values), i + window_size // 2 + 1)

            window_values = pixel_values[start_idx:end_idx]
            window_indices = list(range(start_idx, end_idx))

            if current == min(window_values):
                min_indices = [idx for idx, val in zip(window_indices, window_values) if val == current]
                if i == min(min_indices):
                    local_minima.append(i)

            if current == max(window_values):
                max_indices = [idx for idx, val in zip(window_indices, window_values) if val == current]
                if i == min(max_indices):
                    local_maxima.append(i)

        if len(pixel_values) > 1:
            first_value = pixel_values[0]
            second_value = pixel_values[1]

            if first_value < second_value:
                local_minima.append(0)
            elif first_value > second_value:
                local_maxima.append(0)

        if len(pixel_values) > 1:
            last_idx = len(pixel_values) - 1
            last_value = pixel_values[last_idx]
            second_last_value = pixel_values[last_idx - 1]

            if last_value < second_last_value:
                local_minima.append(last_idx)
            elif last_value > second_last_value:
                local_maxima.append(last_idx)

        local_minima = sorted(list(set(local_minima)))
        local_maxima = sorted(list(set(local_maxima)))

        return local_minima, local_maxima

    def analyze_gradients(self, pixel_values):
        gradients = []

        for i in range(len(pixel_values) - 1):
            gradient = int(pixel_values[i + 1]) - int(pixel_values[i])
            gradients.append(gradient)

        return gradients

    def reconstruct_barcode(self, pixel_values, local_minima, local_maxima):
        corrected_profile = np.zeros(len(pixel_values), dtype=np.uint8)

        all_extrema = sorted(local_minima + local_maxima)

        print(f"Found {len(local_minima)} local minima and {len(local_maxima)} local maxima")
        print(f"Total extrema: {len(all_extrema)}")

        for i in range(len(all_extrema) - 1):
            start_idx = all_extrema[i]
            end_idx = all_extrema[i + 1]

            is_start_min = start_idx in local_minima
            is_start_max = start_idx in local_maxima
            is_end_min = end_idx in local_minima
            is_end_max = end_idx in local_maxima

            segment_length = end_idx - start_idx
            transition_offset = max(0, round(segment_length / 2) - 1)
            midpoint = start_idx + transition_offset

            if is_start_min and is_end_max:
                for j in range(start_idx, midpoint + 1):
                    corrected_profile[j] = 0  # Black
                for j in range(midpoint + 1, end_idx + 1):
                    corrected_profile[j] = 255  # White

            elif is_start_max and is_end_min:
                for j in range(start_idx, midpoint + 1):
                    corrected_profile[j] = 255  # White
                for j in range(midpoint + 1, end_idx + 1):
                    corrected_profile[j] = 0  # Black

            elif is_start_min and is_end_min:
                if segment_length > 0:
                    transition_offset = max(0, round(segment_length / 2) - 1)
                    midpoint = start_idx + transition_offset

                    for j in range(start_idx, midpoint + 1):
                        corrected_profile[j] = 0  # Black
                    for j in range(midpoint + 1, end_idx + 1):
                        corrected_profile[j] = 255  # White

                    print(f"\tMin-to-Min segment {start_idx}-{end_idx}: early transition at {midpoint}, split {midpoint-start_idx+1} black + {end_idx-midpoint} white")
                else:
                    corrected_profile[start_idx] = 0  # Black

            elif is_start_max and is_end_max:
                if segment_length > 0:
                    transition_offset = max(0, round(segment_length / 2) - 1)
                    midpoint = start_idx + transition_offset

                    for j in range(start_idx, midpoint + 1):
                        corrected_profile[j] = 255  # White
                    for j in range(midpoint + 1, end_idx + 1):
                        corrected_profile[j] = 0  # Black

                    print(f"\tMax-to-Max segment {start_idx}-{end_idx}: early transition at {midpoint}, split {midpoint-start_idx+1} white + {end_idx-midpoint} black")
                else:
                    corrected_profile[start_idx] = 255  # White

        if all_extrema:
            first_extrema = all_extrema[0]
            last_extrema = all_extrema[-1]
            corrected_profile_first_extrema = 255 if first_extrema > 0 and first_extrema in local_minima else 0
            corrected_profile_last_extrema = 255 if last_extrema < len(pixel_values) - 1 and last_extrema in local_minima else 0
            for j in range(first_extrema):
                corrected_profile[j] = corrected_profile_first_extrema

            for j in range(last_extrema + 1, len(pixel_values)):
                corrected_profile[j] = corrected_profile_last_extrema

        return corrected_profile

    def create_corrected_image(self, corrected_profile):
        corrected_image = np.zeros((self.height, self.width), dtype=np.uint8)

        for y in range(self.height):
            corrected_image[y, :] = corrected_profile

        self.corrected_image = corrected_image
        return corrected_image

    def save_corrected_image(self, output_path):
        if self.corrected_image is not None:
            cv2.imwrite(output_path, self.corrected_image)
            print(f"Corrected barcode saved to: {output_path}")
        else:
            print("No corrected image to save. Run correct_barcode() first.")

    def visualize_analysis(self, pixel_values, local_minima, local_maxima, corrected_profile):
        fig, ax = plt.subplots(1, 1, figsize=(20, 8))

        spacer_width = 20
        spacer = np.ones((self.height, spacer_width), dtype=np.uint8) * 255

        top_row = np.hstack([spacer, self.gray_image])
        bottom_row = np.hstack([spacer, self.corrected_image])

        stacked_image = np.vstack([top_row, bottom_row])

        ax.imshow(stacked_image, cmap='gray', interpolation='nearest', aspect='auto')
        ax.set_title('Barcode Correction: Original | Corrected', fontsize=16, fontweight='bold')
        ax.axis('off')

        ax.text(-50, self.height//2, 'Original', ha='center', va='center',
               fontsize=14, fontweight='bold', color='black',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        ax.text(-50, self.height + self.height//2, 'Corrected', ha='center', va='center',
               fontsize=14, fontweight='bold', color='black',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig('barcode_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()

    def correct_barcode(self, output_path='corrected_barcode.png', create_visualization=True):
        print("Loading image")
        self.load_image()

        print("Getting first row as hex values")
        hex_values, first_row = self.get_first_row_hex()

        print(f"First row hex values (first 10): {hex_values[:10]}")
        print(f"First row pixel values (first 10): {first_row[:10]}")

        print("Finding local extrema")
        local_minima, local_maxima = self.find_local_extrema(first_row)

        print("Analyzing gradients")
        gradients = self.analyze_gradients(first_row)

        print("Reconstructing barcode")
        corrected_profile = self.reconstruct_barcode(first_row, local_minima, local_maxima)

        print("Creating corrected image")
        self.create_corrected_image(corrected_profile)

        print("Saving corrected image")
        self.save_corrected_image(output_path)

        if create_visualization:
            print("Creating analysis visualization")
            self.visualize_analysis(first_row, local_minima, local_maxima, corrected_profile)

        print("Barcode correction completed!")
        return self.corrected_image

def main():
    corrector = BarcodeCorrector('barcode.png')
    corrector.correct_barcode('corrected_barcode.png')
    print("Process completed successfully")

if __name__ == "__main__":
    main()