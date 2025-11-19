#!/usr/bin/env python3
"""
Health Prediction System Web Interface - With Health Recommendations
"""

import sys
import os
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

try:
    from models.fuzzy_system import HealthFuzzySystem
    FUZZY_AVAILABLE = True
except ImportError as e:
    print(f"Fuzzy system not available: {e}")
    FUZZY_AVAILABLE = False

app = Flask(__name__)

# Khởi tạo hệ mờ
if FUZZY_AVAILABLE:
    fuzzy_system = HealthFuzzySystem()
    print("Fuzzy system initialized successfully!")
else:
    fuzzy_system = None
    print("Running in simple mode (fuzzy system not available)")

class HealthAdvisor:
    """Lớp cung cấp lời khuyên sức khỏe dựa trên kết quả đánh giá"""
    
    @staticmethod
    def get_recommendations(health_data, risk_score, risk_level):
        """Tạo lời khuyên sức khỏe dựa trên dữ liệu và điểm rủi ro"""
        recommendations = {
            'general': [],
            'nutrition': [],
            'exercise': [],
            'lifestyle': [],
            'warning': []
        }
        
        # Đánh giá theo từng chỉ số
        hr = health_data['Heart Rate']
        rr = health_data['Respiratory Rate']
        temp = health_data['Body Temperature']
        oxygen = health_data['Oxygen Saturation']
        systolic = health_data['Systolic Blood Pressure']
        diastolic = health_data['Diastolic Blood Pressure']
        age = health_data['Age']
        bmi = health_data['BMI']
        
        # Lời khuyên chung theo mức độ rủi ro
        if risk_level == 'very_high':
            recommendations['warning'].append("⚠️ TÌNH TRẠNG NGUY HIỂM: Cần đến cơ sở y tế ngay lập tức!")
        elif risk_level == 'high':
            recommendations['general'].append("🔴 Tình trạng sức khỏe đáng lo ngại, nên đi khám bác sĩ sớm")
        elif risk_level == 'medium':
            recommendations['general'].append("🟡 Sức khỏe cần được quan tâm, theo dõi thường xuyên")
        else:
            recommendations['general'].append("🟢 Sức khỏe tốt, duy trì lối sống lành mạnh")
        
        # Lời khuyên theo nhịp tim
        if hr < 60:
            recommendations['general'].append("Nhịp tim hơi thấp, nên nghỉ ngơi đầy đủ")
            recommendations['exercise'].append("Tập thể dục nhẹ nhàng: đi bộ, yoga")
        elif hr > 100:
            recommendations['general'].append("Nhịp tim cao, tránh hoạt động gắng sức")
            recommendations['lifestyle'].append("Thực hành kỹ thuật thở sâu để giảm căng thẳng")
        
        # Lời khuyên theo nhiệt độ
        if temp >= 37.5:
            recommendations['general'].append("Sốt nhẹ, uống nhiều nước và nghỉ ngơi")
            recommendations['nutrition'].append("Ăn thức ăn dễ tiêu: cháo, soup")
            recommendations['nutrition'].append("Uống nước cam, chanh để tăng sức đề kháng")
        elif temp >= 38.5:
            recommendations['warning'].append("⚠️ Sốt cao, cần hạ sốt và theo dõi sát")
        
        # Lời khuyên theo oxy
        if oxygen < 95:
            recommendations['general'].append("Độ bão hòa oxy thấp, cần thở sâu và thông thoáng không khí")
            recommendations['exercise'].append("Tập thở sâu: hít vào 4 giây, thở ra 6 giây")
            if oxygen < 90:
                recommendations['warning'].append("⚠️ Thiếu oxy nghiêm trọng, cần can thiệp y tế")
        
        # Lời khuyên theo huyết áp
        if systolic >= 140 or diastolic >= 90:
            recommendations['general'].append("Huyết áp cao, hạn chế muối và chất béo")
            recommendations['nutrition'].append("Giảm muối trong khẩu phần ăn")
            recommendations['nutrition'].append("Ăn nhiều rau xanh, trái cây")
            recommendations['lifestyle'].append("Tập thể dục đều đặn 30 phút/ngày")
        elif systolic <= 100 or diastolic <= 60:
            recommendations['general'].append("Huyết áp thấp, uống đủ nước và ăn đủ bữa")
            recommendations['nutrition'].append("Có thể uống trà gừng nhẹ")
        
        # Lời khuyên theo BMI
        if bmi < 18.5:
            recommendations['nutrition'].append("Cần tăng cân: ăn đủ 3 bữa chính + 2-3 bữa phụ")
            recommendations['nutrition'].append("Ưu tiên thực phẩm giàu protein: thịt, cá, trứng, sữa")
            recommendations['exercise'].append("Tập thể dục nhẹ kết hợp dinh dưỡng để tăng cơ")
        elif bmi >= 23:
            recommendations['nutrition'].append("Kiểm soát cân nặng: hạn chế đồ ngọt, chất béo")
            recommendations['nutrition'].append("Ăn nhiều chất xơ: rau củ, trái cây ít ngọt")
            recommendations['exercise'].append("Tập cardio 150 phút/tuần: đi bộ nhanh, chạy bộ")
        elif bmi >= 27:
            recommendations['general'].append("Thừa cân, cần giảm cân để cải thiện sức khỏe")
            recommendations['nutrition'].append("Giảm 500 kcal/ngày so với nhu cầu")
        
        # Lời khuyên theo tuổi
        if age >= 60:
            recommendations['general'].append("Tuổi cao, cần khám sức khỏe định kỳ 6 tháng/lần")
            recommendations['exercise'].append("Tập thể dục phù hợp: đi bộ, thái cực quyền")
            recommendations['nutrition'].append("Bổ sung canxi và vitamin D")
        
        # Lời khuyên dinh dưỡng chung
        if not recommendations['nutrition']:
            recommendations['nutrition'].extend([
                "Ăn đa dạng thực phẩm: ngũ cốc, rau củ, đạm, hoa quả",
                "Uống đủ 2 lít nước mỗi ngày",
                "Hạn chế thức ăn nhanh và đồ uống có đường"
            ])
        
        # Lời khuyên vận động chung
        if not recommendations['exercise']:
            recommendations['exercise'].extend([
                "Tập thể dục 30 phút/ngày, 5 ngày/tuần",
                "Kết hợp cardio và tập sức mạnh",
                "Vận động nhẹ nhàng sau mỗi 45 phút ngồi làm việc"
            ])
        
        # Lời khuyên lối sống chung
        if not recommendations['lifestyle']:
            recommendations['lifestyle'].extend([
                "Ngủ đủ 7-8 tiếng mỗi đêm",
                "Hạn chế rượu bia và không hút thuốc",
                "Quản lý stress: thiền, nghe nhạc, đọc sách"
            ])
        
        return recommendations
    
    @staticmethod
    def get_risk_level(risk_score):
        """Xác định mức độ rủi ro"""
        if risk_score >= 80:
            return 'very_high', 'Rất cao'
        elif risk_score >= 60:
            return 'high', 'Cao'
        elif risk_score >= 40:
            return 'medium', 'Trung bình'
        elif risk_score >= 20:
            return 'low', 'Thấp'
        else:
            return 'very_low', 'Rất thấp'

def simple_health_assessment(input_data):
    """Đánh giá sức khỏe đơn giản không cần machine learning"""
    risk_score = 0
    
    # Heart Rate
    hr = input_data['Heart Rate']
    if hr < 50 or hr > 120:
        risk_score += 25
    elif hr < 60 or hr > 100:
        risk_score += 15
    
    # Respiratory Rate
    rr = input_data['Respiratory Rate']
    if rr < 10 or rr > 24:
        risk_score += 20
    elif rr < 12 or rr > 20:
        risk_score += 10
    
    # Body Temperature
    temp = input_data['Body Temperature']
    if temp < 35.5 or temp > 38.5:
        risk_score += 25
    elif temp < 36.0 or temp > 37.5:
        risk_score += 15
    
    # Oxygen Saturation
    oxygen = input_data['Oxygen Saturation']
    if oxygen < 90:
        risk_score += 30
    elif oxygen < 95:
        risk_score += 20
    
    # Blood Pressure
    systolic = input_data['Systolic Blood Pressure']
    diastolic = input_data['Diastolic Blood Pressure']
    if systolic > 160 or diastolic > 100:
        risk_score += 25
    elif systolic > 140 or diastolic > 90:
        risk_score += 15
    elif systolic < 90 or diastolic < 60:
        risk_score += 10
    
    # Age factor
    age = input_data['Age']
    if age > 70:
        risk_score += 10
    elif age > 60:
        risk_score += 5
    
    # BMI factor
    bmi = input_data['BMI']
    if bmi < 16 or bmi > 35:
        risk_score += 15
    elif bmi < 18.5 or bmi > 30:
        risk_score += 10
    elif bmi < 20 or bmi > 25:
        risk_score += 5
    
    return min(risk_score, 100)

def predict_health_metrics(input_data):
    """Dự đoán các chỉ số sức khỏe"""
    try:
        if FUZZY_AVAILABLE and fuzzy_system is not None:
            # Sử dụng hệ mờ nếu có
            health_risk = fuzzy_system.predict_health_risk(input_data)
        else:
            # Sử dụng phương pháp đơn giản
            health_risk = simple_health_assessment(input_data)
        
        # Trả về các chỉ số (trong phiên bản đơn giản, trả về giá trị đầu vào)
        predictions = [
            input_data['Heart Rate'],
            input_data['Respiratory Rate'],
            input_data['Body Temperature'],
            input_data['Oxygen Saturation'],
            input_data['Systolic Blood Pressure'],
            input_data['Diastolic Blood Pressure']
        ]
        
        return predictions, health_risk
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        # Giá trị mặc định
        default_predictions = [72, 16, 36.6, 98.0, 120, 80]
        return default_predictions, 50.0

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Lấy dữ liệu từ form
        data = {
            'Heart Rate': float(request.form['heart_rate']),
            'Respiratory Rate': float(request.form['respiratory_rate']),
            'Body Temperature': float(request.form['body_temp']),
            'Oxygen Saturation': float(request.form['oxygen_sat']),
            'Systolic Blood Pressure': float(request.form['systolic_bp']),
            'Diastolic Blood Pressure': float(request.form['diastolic_bp']),
            'Age': float(request.form['age']),
            'Gender': request.form['gender'],
            'Weight (kg)': float(request.form['weight']),
            'Height (m)': float(request.form['height']),
            'BMI': float(request.form['weight']) / (float(request.form['height']) ** 2)
        }
        
        # Dự đoán
        predictions, health_risk = predict_health_metrics(data)
        
        # Tạo lời khuyên
        risk_level, risk_level_text = HealthAdvisor.get_risk_level(health_risk)
        recommendations = HealthAdvisor.get_recommendations(data, health_risk, risk_level)
        
        result = {
            'success': True,
            'predictions': {
                'heart_rate': round(predictions[0], 2),
                'respiratory_rate': round(predictions[1], 2),
                'body_temperature': round(predictions[2], 2),
                'oxygen_saturation': round(predictions[3], 2),
                'systolic_bp': round(predictions[4], 2),
                'diastolic_bp': round(predictions[5], 2)
            },
            'health_risk': round(health_risk, 2),
            'risk_level': risk_level_text,
            'risk_category': risk_level,
            'recommendations': recommendations,
            'model_used': 'fuzzy_system' if FUZZY_AVAILABLE else 'simple_assessment'
        }
            
    except Exception as e:
        result = {'success': False, 'error': str(e)}
    
    return jsonify(result)

if __name__ == '__main__':
    print("Starting Health Prediction System Web Interface...")
    print("Open http://localhost:5000 in your browser")
    if not FUZZY_AVAILABLE:
        print("NOTE: Running in simple assessment mode")
    app.run(debug=True, host='0.0.0.0', port=5000)