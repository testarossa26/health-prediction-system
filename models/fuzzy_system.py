import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pandas as pd

class HealthFuzzySystem:
    def __init__(self):
        self.setup_fuzzy_system()
    
    def setup_fuzzy_system(self):
        # Định nghĩa các biến đầu vào với phạm vi thực tế
        self.heart_rate = ctrl.Antecedent(np.arange(40, 181, 1), 'heart_rate')  # 40-180 bpm
        self.respiratory_rate = ctrl.Antecedent(np.arange(8, 41, 1), 'respiratory_rate')  # 8-40 lần/phút
        self.body_temp = ctrl.Antecedent(np.arange(35.0, 41.0, 0.1), 'body_temp')  # 35-41°C
        self.oxygen_sat = ctrl.Antecedent(np.arange(70, 101, 0.1), 'oxygen_sat')  # 70-100%
        self.systolic_bp = ctrl.Antecedent(np.arange(80, 201, 1), 'systolic_bp')  # 80-200 mmHg
        self.diastolic_bp = ctrl.Antecedent(np.arange(50, 121, 1), 'diastolic_bp')  # 50-120 mmHg
        self.age = ctrl.Antecedent(np.arange(0, 101, 1), 'age')  # 0-100 tuổi
        self.bmi = ctrl.Antecedent(np.arange(10, 51, 1), 'bmi')  # 10-50 BMI
        
        # Định nghĩa biến đầu ra
        self.health_risk = ctrl.Consequent(np.arange(0, 101, 1), 'health_risk')
        
        # Hàm thành viên cho heart_rate - CẬP NHẬT
        self.heart_rate['very_low'] = fuzz.trimf(self.heart_rate.universe, [40, 40, 50])
        self.heart_rate['low'] = fuzz.trimf(self.heart_rate.universe, [45, 55, 65])
        self.heart_rate['normal'] = fuzz.trimf(self.heart_rate.universe, [60, 75, 90])
        self.heart_rate['high'] = fuzz.trimf(self.heart_rate.universe, [85, 100, 120])
        self.heart_rate['very_high'] = fuzz.trimf(self.heart_rate.universe, [110, 150, 180])
        
        # Hàm thành viên cho respiratory_rate - CẬP NHẬT
        self.respiratory_rate['very_low'] = fuzz.trimf(self.respiratory_rate.universe, [8, 8, 10])
        self.respiratory_rate['low'] = fuzz.trimf(self.respiratory_rate.universe, [9, 11, 13])
        self.respiratory_rate['normal'] = fuzz.trimf(self.respiratory_rate.universe, [12, 16, 20])
        self.respiratory_rate['high'] = fuzz.trimf(self.respiratory_rate.universe, [18, 22, 26])
        self.respiratory_rate['very_high'] = fuzz.trimf(self.respiratory_rate.universe, [24, 32, 40])
        
        # Hàm thành viên cho body_temp - CẬP NHẬT
        self.body_temp['hypothermia'] = fuzz.trimf(self.body_temp.universe, [35.0, 35.0, 35.5])
        self.body_temp['low'] = fuzz.trimf(self.body_temp.universe, [35.3, 35.8, 36.3])
        self.body_temp['normal'] = fuzz.trimf(self.body_temp.universe, [36.1, 36.7, 37.2])
        self.body_temp['fever'] = fuzz.trimf(self.body_temp.universe, [37.0, 37.5, 38.0])
        self.body_temp['high_fever'] = fuzz.trimf(self.body_temp.universe, [37.8, 39.0, 41.0])
        
        # Hàm thành viên cho oxygen_sat - CẬP NHẬT
        self.oxygen_sat['critical'] = fuzz.trimf(self.oxygen_sat.universe, [70, 70, 85])
        self.oxygen_sat['low'] = fuzz.trimf(self.oxygen_sat.universe, [80, 88, 92])
        self.oxygen_sat['normal'] = fuzz.trimf(self.oxygen_sat.universe, [90, 95, 98])
        self.oxygen_sat['high'] = fuzz.trimf(self.oxygen_sat.universe, [96, 99, 100])
        
        # Hàm thành viên cho systolic_bp - CẬP NHẬT
        self.systolic_bp['hypotension'] = fuzz.trimf(self.systolic_bp.universe, [80, 80, 100])
        self.systolic_bp['low_normal'] = fuzz.trimf(self.systolic_bp.universe, [95, 105, 115])
        self.systolic_bp['normal'] = fuzz.trimf(self.systolic_bp.universe, [110, 120, 130])
        self.systolic_bp['pre_hypertension'] = fuzz.trimf(self.systolic_bp.universe, [125, 135, 145])
        self.systolic_bp['hypertension'] = fuzz.trimf(self.systolic_bp.universe, [140, 160, 200])
        
        # Hàm thành viên cho diastolic_bp - CẬP NHẬT
        self.diastolic_bp['hypotension'] = fuzz.trimf(self.diastolic_bp.universe, [50, 50, 60])
        self.diastolic_bp['low_normal'] = fuzz.trimf(self.diastolic_bp.universe, [58, 65, 72])
        self.diastolic_bp['normal'] = fuzz.trimf(self.diastolic_bp.universe, [70, 78, 85])
        self.diastolic_bp['pre_hypertension'] = fuzz.trimf(self.diastolic_bp.universe, [82, 88, 94])
        self.diastolic_bp['hypertension'] = fuzz.trimf(self.diastolic_bp.universe, [90, 100, 120])
        
        # Hàm thành viên cho age - CẬP NHẬT
        self.age['child'] = fuzz.trimf(self.age.universe, [0, 0, 12])
        self.age['teen'] = fuzz.trimf(self.age.universe, [10, 15, 20])
        self.age['young'] = fuzz.trimf(self.age.universe, [18, 30, 40])
        self.age['middle'] = fuzz.trimf(self.age.universe, [35, 50, 65])
        self.age['senior'] = fuzz.trimf(self.age.universe, [60, 75, 90])
        self.age['elderly'] = fuzz.trimf(self.age.universe, [85, 95, 100])
        
        # Hàm thành viên cho bmi - CẬP NHẬT
        self.bmi['severe_thinness'] = fuzz.trimf(self.bmi.universe, [10, 10, 16])
        self.bmi['moderate_thinness'] = fuzz.trimf(self.bmi.universe, [15, 16, 17])
        self.bmi['mild_thinness'] = fuzz.trimf(self.bmi.universe, [16, 17, 18.5])
        self.bmi['normal'] = fuzz.trimf(self.bmi.universe, [18, 22, 25])
        self.bmi['overweight'] = fuzz.trimf(self.bmi.universe, [23, 27, 30])
        self.bmi['obese_i'] = fuzz.trimf(self.bmi.universe, [28, 32, 35])
        self.bmi['obese_ii'] = fuzz.trimf(self.bmi.universe, [33, 37, 40])
        self.bmi['obese_iii'] = fuzz.trimf(self.bmi.universe, [38, 45, 50])
        
        # Hàm thành viên cho health_risk
        self.health_risk['very_low'] = fuzz.trimf(self.health_risk.universe, [0, 0, 20])
        self.health_risk['low'] = fuzz.trimf(self.health_risk.universe, [15, 30, 45])
        self.health_risk['medium'] = fuzz.trimf(self.health_risk.universe, [40, 55, 70])
        self.health_risk['high'] = fuzz.trimf(self.health_risk.universe, [65, 80, 95])
        self.health_risk['very_high'] = fuzz.trimf(self.health_risk.universe, [90, 100, 100])
        
        # Định nghĩa luật mới - CẬP NHẬT
        self.setup_rules()
    
    def setup_rules(self):
        # Các luật cho tình trạng nguy hiểm
        rule1 = ctrl.Rule(
            self.heart_rate['very_high'] | self.heart_rate['very_low'],
            self.health_risk['very_high']
        )
        rule2 = ctrl.Rule(
            self.respiratory_rate['very_high'] | self.respiratory_rate['very_low'],
            self.health_risk['high']
        )
        rule3 = ctrl.Rule(
            self.body_temp['high_fever'] | self.body_temp['hypothermia'],
            self.health_risk['very_high']
        )
        rule4 = ctrl.Rule(
            self.oxygen_sat['critical'],
            self.health_risk['very_high']
        )
        rule5 = ctrl.Rule(
            self.systolic_bp['hypertension'] | self.diastolic_bp['hypertension'],
            self.health_risk['high']
        )
        
        # Các luật cho tình trạng bình thường
        rule6 = ctrl.Rule(
            self.heart_rate['normal'] & 
            self.respiratory_rate['normal'] & 
            self.body_temp['normal'] & 
            self.oxygen_sat['normal'] & 
            self.systolic_bp['normal'] & 
            self.diastolic_bp['normal'],
            self.health_risk['very_low']
        )
        
        # Các luật cho tuổi và BMI
        rule7 = ctrl.Rule(
            (self.age['elderly'] | self.age['senior']) & 
            (self.bmi['obese_ii'] | self.bmi['obese_iii']),
            self.health_risk['high']
        )
        
        # Các luật kết hợp
        rule8 = ctrl.Rule(
            self.body_temp['fever'] & self.heart_rate['high'],
            self.health_risk['medium']
        )
        rule9 = ctrl.Rule(
            self.oxygen_sat['low'] & self.respiratory_rate['high'],
            self.health_risk['high']
        )
        rule10 = ctrl.Rule(
            self.systolic_bp['hypotension'] & self.diastolic_bp['hypotension'],
            self.health_risk['medium']
        )
        
        # Luật cho các trường hợp trung bình
        rule11 = ctrl.Rule(
            (self.heart_rate['low'] | self.heart_rate['high']) & 
            (self.respiratory_rate['low'] | self.respiratory_rate['high']) & 
            self.body_temp['normal'],
            self.health_risk['medium']
        )
        
        rule12 = ctrl.Rule(
            self.bmi['obese_i'] & self.age['middle'],
            self.health_risk['medium']
        )
        
        self.health_ctrl = ctrl.ControlSystem([
            rule1, rule2, rule3, rule4, rule5, rule6, 
            rule7, rule8, rule9, rule10, rule11, rule12
        ])
        self.health_simulation = ctrl.ControlSystemSimulation(self.health_ctrl)
    
    def compute_fuzzy_membership(self, data_row):
        """Tính toán giá trị thành viên tập mờ cho một dòng dữ liệu"""
        inputs = {
            'heart_rate': data_row['Heart Rate'],
            'respiratory_rate': data_row['Respiratory Rate'],
            'body_temp': data_row['Body Temperature'],
            'oxygen_sat': data_row['Oxygen Saturation'],
            'systolic_bp': data_row['Systolic Blood Pressure'],
            'diastolic_bp': data_row['Diastolic Blood Pressure'],
            'age': data_row['Age'],
            'bmi': data_row['BMI']
        }
        
        # Tính toán giá trị thành viên
        membership_values = {}
        
        for var_name, value in inputs.items():
            var = getattr(self, var_name)
            for term in var.terms:
                membership = fuzz.interp_membership(var.universe, var[term].mf, value)
                membership_values[f"{var_name}_{term}"] = membership
        
        return membership_values
    
    def predict_health_risk(self, data_row):
        """Dự đoán mức độ rủi ro sức khỏe"""
        try:
            self.health_simulation.input['heart_rate'] = data_row['Heart Rate']
            self.health_simulation.input['respiratory_rate'] = data_row['Respiratory Rate']
            self.health_simulation.input['body_temp'] = data_row['Body Temperature']
            self.health_simulation.input['oxygen_sat'] = data_row['Oxygen Saturation']
            self.health_simulation.input['systolic_bp'] = data_row['Systolic Blood Pressure']
            self.health_simulation.input['diastolic_bp'] = data_row['Diastolic Blood Pressure']
            self.health_simulation.input['age'] = data_row['Age']
            self.health_simulation.input['bmi'] = data_row['BMI']
            
            self.health_simulation.compute()
            return self.health_simulation.output['health_risk']
        except Exception as e:
            print(f"Error in fuzzy prediction: {e}")
            return 50.0  # Giá trị mặc định nếu có lỗi