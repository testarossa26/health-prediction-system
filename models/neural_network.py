import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.metrics import MeanAbsoluteError
import joblib
import os

class HealthNeuralNetwork:
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.history = None
    
    def build_model(self):
        """Xây dựng mô hình mạng nơ-ron"""
        self.model = Sequential([
            Dense(128, activation='relu', input_shape=(self.input_dim,)),
            Dropout(0.3),
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            Dense(6, activation='linear')  # 6 đầu ra: các chỉ số sức khỏe
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss=MeanSquaredError(),
            metrics=[MeanAbsoluteError()]
        )
    
    def prepare_data(self, X, y):
        """Chuẩn bị dữ liệu cho training"""
        # Chuẩn hóa dữ liệu đầu vào
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y
    
    def train(self, X, y, epochs=100, batch_size=32, validation_split=0.2):
        """Huấn luyện mô hình"""
        X_prepared, y_prepared = self.prepare_data(X, y)
        
        self.history = self.model.fit(
            X_prepared, y_prepared,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """Dự đoán từ dữ liệu đầu vào"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def evaluate(self, X, y):
        """Đánh giá mô hình"""
        X_scaled = self.scaler.transform(X)
        return self.model.evaluate(X_scaled, y)
    
    def save_model(self, filepath):
        """Lưu mô hình"""
        # Tạo thư mục nếu chưa tồn tại
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Đảm bảo filepath có extension .keras
        if not filepath.endswith('.keras'):
            model_path = filepath + '.keras'
        else:
            model_path = filepath
        
        # Lưu model
        self.model.save(model_path)
        
        # Lưu scaler
        scaler_path = filepath + '_scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        
        # Lưu thông tin model
        model_info = {
            'input_dim': self.input_dim
        }
        info_path = filepath + '_info.pkl'
        joblib.dump(model_info, info_path)
        
        print(f"Đã lưu model: {model_path}")
        print(f"Đã lưu scaler: {scaler_path}")
        print(f"Đã lưu info: {info_path}")
    
    def load_model(self, filepath):
        """Tải mô hình"""
        # Đảm bảo filepath có extension .keras
        if not filepath.endswith('.keras'):
            model_path = filepath + '.keras'
        else:
            model_path = filepath
        
        # Tải model
        self.model = tf.keras.models.load_model(model_path)
        
        # Tải scaler
        scaler_path = filepath + '_scaler.pkl'
        self.scaler = joblib.load(scaler_path)
        
        # Tải thông tin model
        info_path = filepath + '_info.pkl'
        model_info = joblib.load(info_path)
        self.input_dim = model_info['input_dim']
        
        print(f"Đã tải model: {model_path}")
        print(f"Đã tải scaler: {scaler_path}")

def create_training_data(fuzzy_system, data_path):
    """Tạo dữ liệu training từ hệ mờ"""
    # Đọc dữ liệu đã xử lý
    df = pd.read_csv(data_path)
    
    # Tính toán giá trị thành viên tập mờ
    fuzzy_features = []
    health_risks = []
    
    print("Đang tính toán giá trị thành viên tập mờ...")
    for idx, row in df.iterrows():
        if idx % 1000 == 0:
            print(f"Đã xử lý {idx}/{len(df)} mẫu...")
            
        membership = fuzzy_system.compute_fuzzy_membership(row)
        fuzzy_features.append(list(membership.values()))
        health_risks.append(fuzzy_system.predict_health_risk(row))
    
    # Tạo DataFrame cho features fuzzy
    fuzzy_df = pd.DataFrame(fuzzy_features, columns=list(membership.keys()))
    fuzzy_df['health_risk'] = health_risks
    
    # Chuẩn bị dữ liệu đầu vào và đầu ra
    X = fuzzy_df.drop('health_risk', axis=1)
    
    # Các chỉ số sức khỏe cần dự đoán
    y = df[['Heart Rate', 'Respiratory Rate', 'Body Temperature', 
            'Oxygen Saturation', 'Systolic Blood Pressure', 'Diastolic Blood Pressure']]
    
    print(f"Tạo xong dữ liệu training: X.shape={X.shape}, y.shape={y.shape}")
    
    return X, y, fuzzy_df