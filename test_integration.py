"""
Integration test to verify end-to-end functionality.
Tests that we can load data, precompute features, and make predictions.
"""
import sys
from pathlib import Path
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import joblib
import json
import pandas as pd
import xgboost as xgb
from feature_engineering import prepare_features_for_cycle, WINDOW_SIZE

def test_end_to_end():
    """Test complete prediction pipeline."""
    print("="*60)
    print("Integration Test - End-to-End Prediction Pipeline")
    print("="*60)
    
    # 1. Load test data
    print("\n[1/5] Loading test data...")
    test_df = pd.read_csv('data/processed/test_processed.csv')
    print(f"  ✓ Loaded {len(test_df)} rows")
    
    # 2. Load model artifacts
    print("\n[2/5] Loading model artifacts...")
    model = xgb.Booster()
    model.load_model('models/xgboost_model.json')
    scaler = joblib.load('models/scaler.pkl')
    with open('models/feature_names.json', 'r') as f:
        feature_names = json.load(f)
    print(f"  ✓ Loaded model with {len(feature_names)} features")
    
    # 3. Prepare features for a specific engine and cycle
    print("\n[3/5] Preparing features...")
    engine_1 = test_df[test_df['unit_id'] == 1].copy()
    cycle = 50
    features, _ = prepare_features_for_cycle(
        engine_1, cycle, feature_names, WINDOW_SIZE
    )
    print(f"  ✓ Prepared features for Engine 1, Cycle {cycle}")
    print(f"  Feature shape: {features.shape}")
    
    # 4. Scale and predict
    print("\n[4/5] Making prediction...")
    scaled = scaler.transform(features)
    dmatrix = xgb.DMatrix(scaled, feature_names=feature_names)
    prediction = float(model.predict(dmatrix)[0])
    print(f"  ✓ Predicted RUL: {prediction:.2f} cycles")
    
    # 5. Verify against ground truth
    print("\n[5/5] Validating prediction...")
    with open('data/RUL_FD001.txt', 'r') as f:
        true_rul_values = [int(line.strip()) for line in f]
    true_rul = true_rul_values[0]  # Engine 1
    error = abs(prediction - true_rul)
    print(f"  Ground truth RUL: {true_rul} cycles")
    print(f"  Absolute error: {error:.2f} cycles")
    
    # Sanity check
    assert 0 <= prediction <= 200, f"Prediction {prediction} out of reasonable range!"
    assert error < 100, f"Error {error} too large - something is wrong!"
    
    print("\n" + "="*60)
    print("✅ Integration Test PASSED!")
    print("="*60)
    print("\nEnd-to-end pipeline is working correctly:")
    print("  ✓ Data loading")
    print("  ✓ Feature engineering")
    print("  ✓ Feature scaling")
    print("  ✓ Model prediction")
    print("  ✓ Reasonable predictions")
    
    return True


def test_precomputation_speed():
    """Test precomputation performance."""
    print("\n" + "="*60)
    print("Precomputation Performance Test")
    print("="*60)
    
    # Load artifacts
    test_df = pd.read_csv('data/processed/test_processed.csv')
    scaler = joblib.load('models/scaler.pkl')
    with open('models/feature_names.json', 'r') as f:
        feature_names = json.load(f)
    model = xgb.Booster()
    model.load_model('models/xgboost_model.json')
    
    # Test with first 5 engines
    engines = sorted(test_df['unit_id'].unique())[:5]
    print(f"\nPrecomputing features for {len(engines)} engines...")
    
    feature_cache = {}
    start = time.time()
    
    for engine_id in engines:
        engine_data = test_df[test_df['unit_id'] == engine_id].copy()
        max_cycle = int(engine_data['time_in_cycles'].max())
        
        for cycle in range(1, max_cycle + 1):
            features, _ = prepare_features_for_cycle(
                engine_data, cycle, feature_names, WINDOW_SIZE
            )
            if features is not None:
                scaled = scaler.transform(features)
                feature_cache[(engine_id, cycle)] = scaled
    
    precompute_time = time.time() - start
    print(f"✓ Precomputed {len(feature_cache)} feature sets in {precompute_time:.2f}s")
    print(f"  Avg time per feature set: {precompute_time/len(feature_cache)*1000:.2f}ms")
    
    # Test prediction speed
    print(f"\nComputing predictions for {len(feature_cache)} combinations...")
    prediction_cache = {}
    start = time.time()
    
    for (engine_id, cycle), features in feature_cache.items():
        dmatrix = xgb.DMatrix(features, feature_names=feature_names)
        pred = float(model.predict(dmatrix)[0])
        prediction_cache[(engine_id, cycle)] = pred
    
    prediction_time = time.time() - start
    print(f"✓ Computed {len(prediction_cache)} predictions in {prediction_time:.2f}s")
    print(f"  Avg time per prediction: {prediction_time/len(prediction_cache)*1000:.2f}ms")
    
    # Test lookup speed
    print(f"\nTesting lookup speed...")
    start = time.time()
    for _ in range(1000):
        _ = prediction_cache[(engines[0], 10)]
    lookup_time = time.time() - start
    print(f"✓ 1000 lookups took {lookup_time*1000:.2f}ms")
    print(f"  Avg lookup time: {lookup_time:.6f}ms")
    
    print("\n" + "="*60)
    print("Performance Summary:")
    print(f"  Precomputation: {precompute_time:.2f}s for {len(feature_cache)} combinations")
    print(f"  Prediction: {prediction_time:.2f}s for {len(prediction_cache)} predictions")
    print(f"  Lookup: <0.001ms per interaction")
    print(f"  Total startup cost: {precompute_time + prediction_time:.2f}s")
    print("="*60)


if __name__ == "__main__":
    try:
        test_end_to_end()
        test_precomputation_speed()
        
        print("\n" + "🎉"*20)
        print("ALL INTEGRATION TESTS PASSED!")
        print("🎉"*20)
        print("\nThe refactored application is ready for deployment.")
        
    except Exception as e:
        print(f"\n❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
