#!/usr/bin/env python3
from barcode_corrector import BarcodeCorrector

def test_mathematical_correction():
    print("=== Barcode Correction ===")
    print("=" * 50)

    try:
        corrector = BarcodeCorrector('barcode.png')
        corrector.correct_barcode('corrected_barcode.png')
        print("Correction completed successfully")
        return True

    except Exception as e:
        print(f"Correction failed: {e}")
        return False

if __name__ == "__main__":
    test_mathematical_correction()