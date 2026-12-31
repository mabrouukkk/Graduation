import pymongo
from pymongo import MongoClient, monitoring
import csv
import os
import numpy as np
from scipy import stats
import math
import joblib
from collections import OrderedDict
import time
from datetime import datetime
import threading

# Global variables for tracking processed documents
processed_ids = set()
last_processed_time = None
processed_collections = set()

class CollectionWatcher:
    def __init__(self, db, batch_size=10):
        self.db = db
        self.batch_size = batch_size
        self.active_watchers = {}
        self.lock = threading.Lock()
        self.new_docs_buffers = {}  # Buffer for each collection
        
    def start_watching(self):
        """Start watching all existing collections and set up collection creation monitoring"""
        # First, process all existing collections
        self.initialize_existing_collections()
        
        # Then start watching for new collections and documents
        self.start_collection_watch()
        
    def initialize_existing_collections(self):
        """Process all existing collections in the database"""
        collections = self.db.list_collection_names()
        print(f"\nFound {len(collections)} existing collections:")
        
        for collection_name in collections:
            if collection_name not in ['system.indexes', 'user_predictions']:  # Skip system collections and predictions
                print(f"  - {collection_name}")
                self.process_collection_initial(collection_name)
                with self.lock:
                    processed_collections.add(collection_name)
                    self.new_docs_buffers[collection_name] = []
    
    def process_collection_initial(self, collection_name):
        """Process initial documents in a collection"""
        collection = self.db[collection_name]
        total_docs = collection.count_documents({})
        
        if total_docs == 0:
            print(f"Collection '{collection_name}' is empty. Skipping initial processing...")
            return 0
        
        print(f"\nProcessing initial {total_docs} documents in collection '{collection_name}'...")
        
        # Create user_data folder if it doesn't exist
        os.makedirs("user_data", exist_ok=True)
        
        # Create output filename for raw batched data
        raw_output_filename = os.path.join("user_data", f"{collection_name}_batched_data.csv")
        
        # Fetch all documents at once (for small to medium collections)
        all_docs = list(collection.find({}))
        
        # Mark these documents as processed
        global processed_ids
        for doc in all_docs:
            processed_ids.add(doc['_id'])
        
        batch_number = 1
        all_batched_rows = []
        
        # Process documents in batches
        for i in range(0, len(all_docs), self.batch_size):
            batch = all_docs[i:i + self.batch_size]
            combined_row = combine_batch_data(batch)
            all_batched_rows.append(combined_row)
            
            print(f"  Processed batch {batch_number} ({len(batch)} documents)")
            batch_number += 1
        
        # Save raw batched data to CSV
        if all_batched_rows:
            header = create_csv_header()
            
            with open(raw_output_filename, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(header)
                writer.writerows(all_batched_rows)
            
            print(f"  ✓ Saved {len(all_batched_rows)} batched rows to '{raw_output_filename}'")
            
            # Generate features for this collection
            collection_features = []
            for batch_row in all_batched_rows:
                features = extract_features_from_batch_row(batch_row, collection_name)
                collection_features.append(features)
            
            print(f"  ✓ Generated {len(collection_features)} feature rows for collection '{collection_name}'")
            
            # Append to combined features file
            append_to_combined_features(collection_features)
            
            # Make predictions for these features
            make_predictions(collection_features, self.db)
            
        return len(all_docs)
    
    def start_collection_watch(self):
        """Start watching for new collections and documents in all collections"""
        # Start a thread to periodically check for new collections
        collection_checker = threading.Thread(target=self.monitor_collections, daemon=True)
        collection_checker.start()
        
        # Start watching existing collections
        for collection_name in processed_collections:
            self.start_collection_change_stream(collection_name)
    
    def monitor_collections(self):
        """Periodically check for new collections in the database"""
        while True:
            try:
                current_collections = set(self.db.list_collection_names())
                current_collections.discard('system.indexes')  # Skip system collections
                current_collections.discard('user_predictions')  # Skip predictions collection
                
                # Find new collections that haven't been processed
                new_collections = current_collections - processed_collections
                
                if new_collections:
                    print(f"\nFound {len(new_collections)} new collections:")
                    for col in new_collections:
                        print(f"  - {col}")
                    
                    for collection_name in new_collections:
                        with self.lock:
                            processed_collections.add(collection_name)
                            self.new_docs_buffers[collection_name] = []
                        
                        # Process initial documents in the new collection
                        self.process_collection_initial(collection_name)
                        
                        # Start watching the new collection
                        self.start_collection_change_stream(collection_name)
                
                time.sleep(5)  # Check for new collections every 5 seconds
                
            except Exception as e:
                print(f"Error monitoring collections: {e}")
                time.sleep(5)
    
    def start_collection_change_stream(self, collection_name):
        """Start watching a specific collection for changes"""
        if collection_name in self.active_watchers:
            return
            
        print(f"\nStarting change stream for collection '{collection_name}'")
        
        def watch_collection():
            collection = self.db[collection_name]
            pipeline = [{'$match': {'operationType': 'insert'}}]
            
            try:
                with collection.watch(pipeline) as change_stream:
                    for change in change_stream:
                        try:
                            doc = change['fullDocument']
                            doc_id = doc['_id']
                            
                            # Skip if we've already processed this document
                            if doc_id in processed_ids:
                                continue
                                
                            # Add to processed set
                            processed_ids.add(doc_id)
                            
                            # Add to buffer
                            with self.lock:
                                if collection_name not in self.new_docs_buffers:
                                    self.new_docs_buffers[collection_name] = []
                                self.new_docs_buffers[collection_name].append(doc)
                                
                                # Check if buffer has enough documents
                                if len(self.new_docs_buffers[collection_name]) >= self.batch_size:
                                    # Get the batch and clear buffer
                                    batch_to_process = self.new_docs_buffers[collection_name][:self.batch_size]
                                    self.new_docs_buffers[collection_name] = self.new_docs_buffers[collection_name][self.batch_size:]
                                    
                                    # Process the batch (without lock to avoid blocking)
                                    threading.Thread(target=self.process_new_batch, 
                                                   args=(collection_name, batch_to_process)).start()
                            
                        except Exception as e:
                            print(f"Error processing change in collection '{collection_name}': {e}")
            
            except Exception as e:
                print(f"Change stream error for collection '{collection_name}': {e}")
                # Attempt to restart the watcher after a delay
                time.sleep(5)
                self.start_collection_change_stream(collection_name)
        
        # Start the watcher in a new thread
        watcher_thread = threading.Thread(target=watch_collection, daemon=True)
        watcher_thread.start()
        
        with self.lock:
            self.active_watchers[collection_name] = watcher_thread
    
    def process_new_batch(self, collection_name, batch_docs):
        """Process a batch of new documents"""
        try:
            if not batch_docs:
                return
                
            print(f"\nProcessing {len(batch_docs)} new documents in collection '{collection_name}'...")
            
            # Create user_data folder if it doesn't exist
            os.makedirs("user_data", exist_ok=True)
            
            # Append to existing raw batched data file or create new
            raw_output_filename = os.path.join("user_data", f"{collection_name}_batched_data.csv")
            
            # Check if file exists to determine if we need to write header
            write_header = not os.path.exists(raw_output_filename)
            
            # Process the batch
            combined_row = combine_batch_data(batch_docs)
            
            # Append raw batched data to CSV
            header = create_csv_header()
            
            with open(raw_output_filename, 'a', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)
                if write_header:
                    writer.writerow(header)
                writer.writerow(combined_row)
            
            print(f"  ✓ Appended batch to '{raw_output_filename}'")
            
            # Generate features for this batch
            features = extract_features_from_batch_row(combined_row, collection_name)
            
            print(f"  ✓ Generated new feature row for collection '{collection_name}'")
            
            # Append to combined features file
            append_to_combined_features([features])
            
            # Make predictions
            make_predictions([features], self.db)
            
        except Exception as e:
            print(f"Error processing new batch in collection '{collection_name}': {e}")

def save_predictions_to_mongodb(db, predictions_data):
    """
    Save prediction results to MongoDB collection 'user_predictions'
    
    Args:
        db: MongoDB database object
        predictions_data: List of prediction dictionaries containing:
            - timestamp
            - collection (user name)
            - batch_number
            - prediction
            - confidence
            - top3_predictions
    """
    try:
        if not predictions_data:
            return
            
        predictions_collection = db['user_predictions']
        
        # Prepare documents for insertion
        docs_to_insert = []
        for pred in predictions_data:
            doc = {
                'timestamp': datetime.fromisoformat(pred['timestamp']),
                'user_name': pred['collection'],
                'prediction': pred['prediction'],
                'confidence': float(pred['confidence'].replace('%', '')) if pred['confidence'] != 'N/A' else 0.0,
                'top_predictions': pred['top3_predictions'],
                'batch_number': pred['batch_number']
            }
            docs_to_insert.append(doc)
        
        # Insert documents
        result = predictions_collection.insert_many(docs_to_insert)
        print(f"  ✓ Saved {len(result.inserted_ids)} predictions to MongoDB 'user_predictions' collection")
        
    except Exception as e:
        print(f"Error saving predictions to MongoDB: {e}")

def connect_to_mongodb():
    """Connect to MongoDB using the provided connection string"""
    connection_string = "mongodb+srv://abdelrahmanahmed37:abdelrahmanahmed37@sensordata.yrt66.mongodb.net/?retryWrites=true&w=majority&appName=sensordata"
    
    try:
        client = MongoClient(connection_string)
        # Test the connection
        client.admin.command('ping')
        print("Successfully connected to MongoDB!")
        return client
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}")
        return None

def extract_sensor_data(doc):
    """
    Extract only the required sensor data fields from a document
    Round to 2 decimal places and replace zeros with 1
    
    Args:
        doc: MongoDB document
    
    Returns:
        List of values in order: accX, accY, accZ, gyroX, gyroY, gyroZ, speed
    """
    try:
        raw_values = [
            doc.get('accX', 0),
            doc.get('accY', 0),
            doc.get('accZ', 0),
            doc.get('gyroX', 0),
            doc.get('gyroY', 0),
            doc.get('gyroZ', 0),
            doc.get('speed', 0)
        ]
        
        # Round to 2 decimal places and replace zeros with 1
        processed_values = []
        for value in raw_values:
            # Round to 2 decimal places
            rounded_value = round(float(value), 2)
            # Replace zero with 1
            if rounded_value == 0.0:
                rounded_value = 1.0
            processed_values.append(rounded_value)
        
        return processed_values
        
    except Exception as e:
        print(f"Error extracting data from document: {e}")
        return [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

def combine_batch_data(batch_docs):
    """
    Combine 10 documents into one row with all sensor values
    
    Args:
        batch_docs: List of up to 10 documents
    
    Returns:
        List of combined sensor values (70 values max: 7 fields × 10 docs)
    """
    combined_row = []
    
    for doc in batch_docs:
        sensor_data = extract_sensor_data(doc)
        combined_row.extend(sensor_data)
    
    # If we have less than 10 documents, pad with 1.0 instead of zeros
    while len(combined_row) < 70:  # 7 fields × 10 docs = 70 values
        combined_row.append(1.0)
    
    return combined_row

def create_csv_header():
    """Create CSV header for the combined data"""
    fields = ['accX', 'accY', 'accZ', 'gyroX', 'gyroY', 'gyroZ', 'speed']
    header = []
    
    for i in range(1, 11):  # 10 documents
        for field in fields:
            header.append(f'doc{i}_{field}')
    
    return header

def calculate_features(data, field_name):
    """
    Calculate comprehensive statistical features for a data array
    
    Args:
        data: numpy array of sensor values
        field_name: name of the sensor field (accX, accY, etc.)
    
    Returns:
        Dictionary of calculated features
    """
    features = {}
    
    if len(data) == 0:
        # Return default values if no data
        feature_names = ['mean', 'min', 'max', 'median', 'std_dev', 'coeff_var', 
                        'peak_to_peak', 'percentile_25', 'percentile_75', 
                        'interquartile_range', 'skewness', 'kurtosis', 'signal_power',
                        'root_mean_square', 'peak_intensity', 'autocorrelation',
                        'trapezoidal_integration', 'pitch_angle', 'roll_angle',
                        'signal_magnitude_area', 'signal_vector_magnitude',
                        'median_crossings', 'psd']
        for name in feature_names:
            features[f'{field_name}_{name}'] = 0.0
        return features
    
    data = np.array(data)
    
    # Basic statistical features
    features[f'{field_name}_mean'] = round(np.mean(data), 6)
    features[f'{field_name}_min'] = round(np.min(data), 6)
    features[f'{field_name}_max'] = round(np.max(data), 6)
    features[f'{field_name}_median'] = round(np.median(data), 6)
    
    std_dev = np.std(data)
    features[f'{field_name}_std_dev'] = round(std_dev, 6)
    
    # Coefficient of variation
    mean_val = np.mean(data)
    features[f'{field_name}_coeff_var'] = round(std_dev / mean_val if mean_val != 0 else 0, 6)
    
    # Peak to peak
    features[f'{field_name}_peak_to_peak'] = round(np.max(data) - np.min(data), 6)
    
    # Percentiles
    features[f'{field_name}_percentile_25'] = round(np.percentile(data, 25), 6)
    features[f'{field_name}_percentile_75'] = round(np.percentile(data, 75), 6)
    features[f'{field_name}_interquartile_range'] = round(
        np.percentile(data, 75) - np.percentile(data, 25), 6)
    
    # Skewness and Kurtosis
    features[f'{field_name}_skewness'] = round(stats.skew(data), 6)
    features[f'{field_name}_kurtosis'] = round(stats.kurtosis(data), 6)
    
    # Signal power
    features[f'{field_name}_signal_power'] = round(np.sum(data**2), 6)
    
    # Root mean square
    features[f'{field_name}_root_mean_square'] = round(np.sqrt(np.mean(data**2)), 6)
    
    # Peak intensity (maximum absolute value)
    features[f'{field_name}_peak_intensity'] = round(np.max(np.abs(data)), 6)
    
    # Autocorrelation (lag-1)
    if len(data) > 1:
        autocorr = np.corrcoef(data[:-1], data[1:])[0, 1]
        features[f'{field_name}_autocorrelation'] = round(autocorr if not np.isnan(autocorr) else 0, 6)
    else:
        features[f'{field_name}_autocorrelation'] = 0.0
    
    # Trapezoidal integration
    features[f'{field_name}_trapezoidal_integration'] = round(np.trapz(data), 6)
    
    # Pitch and Roll angles (for accelerometer data)
    if field_name.startswith('acc'):
        # Simplified angle calculations
        features[f'{field_name}_pitch_angle'] = round(
            math.atan2(mean_val, math.sqrt(mean_val**2 + std_dev**2)) * 180 / math.pi, 6)
        features[f'{field_name}_roll_angle'] = round(
            math.atan2(std_dev, math.sqrt(mean_val**2 + std_dev**2)) * 180 / math.pi, 6)
    else:
        features[f'{field_name}_pitch_angle'] = 0.0
        features[f'{field_name}_roll_angle'] = 0.0
    
    # Signal Magnitude Area
    features[f'{field_name}_signal_magnitude_area'] = round(np.sum(np.abs(data)), 6)
    
    # Signal Vector Magnitude
    features[f'{field_name}_signal_vector_magnitude'] = round(np.sqrt(np.sum(data**2)), 6)
    
    # Median crossings
    median_val = np.median(data)
    crossings = np.sum(np.diff(np.sign(data - median_val)) != 0)
    features[f'{field_name}_median_crossings'] = crossings
    
    # Power Spectral Density (dominant frequency component)
    fft = np.fft.fft(data)
    psd = np.abs(fft)**2
    features[f'{field_name}_psd'] = round(np.max(psd), 6)
    
    return features

def extract_features_from_batch_row(batch_row, collection_name):
    """
    Extract features from a batched row of data
    
    Args:
        batch_row: List of 70 values (7 fields × 10 documents)  
        collection_name: Name of the collection (without batch numbers)
    
    Returns:
        Dictionary of features for all sensor fields
    """
    # Split the batch row into individual sensor arrays
    accx_data = batch_row[0::7]  # Every 7th element starting from 0
    accy_data = batch_row[1::7]  # Every 7th element starting from 1
    accz_data = batch_row[2::7]  # Every 7th element starting from 2
    gyrox_data = batch_row[3::7]  # Every 7th element starting from 3
    gyroy_data = batch_row[4::7]  # Every 7th element starting from 4
    gyroz_data = batch_row[5::7]  # Every 7th element starting from 5
    speed_data = batch_row[6::7]  # Every 7th element starting from 6
    
    # Calculate features for each sensor
    all_features = {'collection': collection_name}
    
    all_features.update(calculate_features(accx_data, 'accx'))
    all_features.update(calculate_features(accy_data, 'accy'))
    all_features.update(calculate_features(accz_data, 'accz'))
    all_features.update(calculate_features(gyrox_data, 'gyrox'))
    all_features.update(calculate_features(gyroy_data, 'gyroy'))
    all_features.update(calculate_features(gyroz_data, 'gyroz'))
    all_features.update(calculate_features(speed_data, 'speed'))
    
    # Add behavior column (placeholder)
    all_features['behaviour'] = 'unknown'
    
    return all_features

def load_random_forest_model(model_path):
    """
    Load the saved Random Forest model, scaler, and label encoder from file.
    """
    try:
        loaded = joblib.load(model_path)
        
        model = loaded['model']
        scaler = loaded['scaler']
        label_encoder = loaded['label_encoder']
        feature_names = loaded['feature_names']
        
        return model, scaler, label_encoder, feature_names
        
    except Exception as e:
        print(f"Error loading Random Forest model: {e}")
        return None, None, None, None

def create_features_csv_header():
    """Create CSV header for the features data"""
    sensor_fields = ['accx', 'accy', 'accz', 'gyrox', 'gyroy', 'gyroz', 'speed']
    feature_names = ['mean', 'min', 'max', 'median', 'std_dev', 'coeff_var', 
                    'peak_to_peak', 'percentile_25', 'percentile_75', 
                    'interquartile_range', 'skewness', 'kurtosis', 'signal_power',
                    'root_mean_square', 'peak_intensity', 'autocorrelation',
                    'trapezoidal_integration', 'pitch_angle', 'roll_angle',
                    'signal_magnitude_area', 'signal_vector_magnitude',
                    'median_crossings', 'psd']
    
    header = ['collection']
    for sensor in sensor_fields:
        for feature in feature_names:
            header.append(f'{sensor}_{feature}')
    header.append('behaviour')
    
    return header

def prepare_features_for_model(feature_row, scaler=None):
    """
    Prepare feature row for model prediction by extracting only numeric features,
    excluding the first and last column.
    
    Args:
        feature_row: Dictionary containing features
        scaler: Optional StandardScaler for feature normalization
    
    Returns:
        numpy array of feature values
    """
    # Extract only numeric features (exclude 'collection' and 'behaviour' columns)
    numeric_features = []
    for key, value in feature_row.items():
        if key not in ['collection', 'behaviour']:
            numeric_features.append(float(value))

    features_array = np.array(numeric_features, dtype=np.float32).reshape(1, -1)

    # Apply scaling if scaler is provided
    if scaler is not None:
        features_array = scaler.transform(features_array)

    return features_array.flatten()

def predict_with_model(model, features, label_encoder=None):
    """
    Make prediction using the loaded Random Forest model
    
    Args:
        model: Loaded Random Forest model
        features: numpy array of features
        label_encoder: Optional label encoder for decoding predictions
    
    Returns:
        Prediction result (class name if label_encoder is provided, otherwise class index)
    """
    try:
        if model is None:
            return "model_not_loaded", []
        
        # Make prediction
        prediction = model.predict(features.reshape(1, -1))[0]
        
        # Get probabilities for all classes
        probabilities = model.predict_proba(features.reshape(1, -1))[0]
        
        # Decode prediction if label encoder is available
        if label_encoder is not None:
            decoded_prediction = label_encoder.inverse_transform([prediction])[0]
        else:
            decoded_prediction = prediction
        
        # Get top 3 predictions with probabilities
        top3_indices = np.argsort(probabilities)[-3:][::-1]
        top3_predictions = []
        
        if label_encoder is not None:
            for idx in top3_indices:
                class_name = label_encoder.classes_[idx]
                confidence = probabilities[idx] * 100
                top3_predictions.append((class_name, confidence))
        else:
            for idx in top3_indices:
                confidence = probabilities[idx] * 100
                top3_predictions.append((idx, confidence))
        
        return decoded_prediction, top3_predictions
        
    except Exception as e:
        print(f"Error making prediction: {e}")
        return "prediction_error", []

def make_predictions(new_features, db=None):
    """
    Make predictions for new feature rows and append to predictions file
    
    Args:
        new_features: List of feature dictionaries to predict
        db: Optional MongoDB database object for saving predictions
    """
    try:
        if not new_features:
            return
            
        model_path = "car_movement_random_forest_model.pkl"
        
        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"\n✗ Model file '{model_path}' not found. Skipping predictions.")
            print("Make sure the model file is in the same directory as this script.")
            return
        
        # Load model components
        model, scaler, label_encoder, feature_names = load_random_forest_model(model_path)
        
        if model is None:
            print("✗ Failed to load model. Skipping predictions.")
            return
        
        print(f"\nMaking predictions for {len(new_features)} new feature rows...")
        
        # Predictions file
        predictions_filename = "predictions.csv"
        
        # Check if file exists to determine if we need to write header
        write_header = not os.path.exists(predictions_filename)
        
        predictions_data = []
        for i, feature_row in enumerate(new_features):
            try:
                # Prepare features for model (with scaling)
                features = prepare_features_for_model(feature_row, scaler)
                
                # Make prediction
                prediction, top3 = predict_with_model(model, features, label_encoder)
                
                # Store collection name and prediction
                predictions_data.append({
                    'timestamp': datetime.now().isoformat(),
                    'collection': feature_row['collection'],
                    'batch_number': i + 1,
                    'prediction': prediction,
                    'confidence': f"{top3[0][1]:.2f}%" if top3 else "N/A",
                    'top3_predictions': "; ".join([f"{name} ({conf:.2f}%)" for name, conf in top3]) if top3 else "N/A"
                })
                
                print(f"  Predicted: {prediction} (Confidence: {top3[0][1]:.2f}%)")
                    
            except Exception as pred_error:
                print(f"Error predicting for batch {i + 1}: {pred_error}")
                predictions_data.append({
                    'timestamp': datetime.now().isoformat(),
                    'collection': feature_row['collection'],
                    'batch_number': i + 1,
                    'prediction': 'error',
                    'confidence': 'N/A',
                    'top3_predictions': 'N/A'
                })
        
        # Append predictions to CSV
        with open(predictions_filename, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['timestamp', 'collection', 'batch_number', 'prediction', 'confidence', 'top3_predictions'])
            if write_header:
                writer.writeheader()
            writer.writerows(predictions_data)
        
        print(f"✓ Appended {len(predictions_data)} predictions to '{predictions_filename}'")
        
        # Save predictions to MongoDB if db is provided
        if db is not None:
            save_predictions_to_mongodb(db, predictions_data)
        
    except Exception as e:
        print(f"Error making predictions: {e}")

def append_to_combined_features(new_features):
    """
    Append new features to the combined features CSV file
    
    Args:
        new_features: List of feature dictionaries to append
    """
    try:
        if not new_features:
            return
            
        combined_features_filename = os.path.join("user_data", "all_collections_features.csv")
        features_header = create_features_csv_header()
        
        # Replace NaN and 0 values with 0.01 in all feature rows
        cleaned_features = []
        for feature_row in new_features:
            cleaned_row = {}
            for key, value in feature_row.items():
                if key in ['collection', 'behaviour']:
                    # Keep non-numeric columns as-is
                    cleaned_row[key] = value
                else:
                    # Replace NaN, inf, and 0 with 0.01 for numeric columns
                    if isinstance(value, (int, float)):
                        if np.isnan(value) or np.isinf(value) or value == 0:
                            cleaned_row[key] = 0.01
                        else:
                            cleaned_row[key] = value
                    else:
                        cleaned_row[key] = value
            cleaned_features.append(cleaned_row)
        
        # Check if file exists to determine if we need to write header
        write_header = not os.path.exists(combined_features_filename)
        
        with open(combined_features_filename, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=features_header)
            if write_header:
                writer.writeheader()
            writer.writerows(cleaned_features)
        
        print(f"  ✓ Appended {len(cleaned_features)} feature rows to '{combined_features_filename}'")
        
    except Exception as e:
        print(f"Error appending to combined features file: {e}")

def main():
    # Connect to MongoDB
    client = connect_to_mongodb()
    
    if client is None:
        return
    
    try:
        print(f"\nStarting MongoDB monitoring for database: 'test'")
        print(f"Batch size: 10 documents per row")
        print(f"Fields processed: accX, accY, accZ, gyroX, gyroY, gyroZ, speed")
        print("-" * 60)
        
        # Initialize the collection watcher
        db = client["test"]
        watcher = CollectionWatcher(db)
        watcher.start_watching()
        
        # Keep the main thread alive
        while True:
            time.sleep(1)
        
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped by user")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        # Close the connection
        client.close()
        print("\nConnection closed.")

if __name__ == "__main__":
    main()