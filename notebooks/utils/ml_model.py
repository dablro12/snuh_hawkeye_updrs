
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from scipy.stats import mode
import numpy as np
import shap
import pandas as pd
from collections import Counter

# 모델 import
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not available")


class MultiModelFoldTrainer:
    """여러 모델을 비교하는 K-Fold Cross Validation Trainer"""
    
    def __init__(self, models_to_train=None, n_splits=5, random_state=123, T=0.01, sampling_config=None, n_classes=None):
        """
        Parameters:
        -----------
        models_to_train : list, optional
            학습할 모델 이름 리스트. None이면 모든 가능한 모델 사용
            가능한 모델: 'CatBoost', 'XGBoost', 'LightGBM', 'RandomForest', 
                        'GradientBoosting', 'LogisticRegression', 'SVM', 'MLP'
        n_splits : int
            K-Fold 분할 수
        random_state : int
            랜덤 시드
        T : float
            Softmax temperature parameter
        sampling_config : dict, optional
            샘플링 설정. None이면 샘플링 적용 안 함
            예: {'type': 'oversample', 'params': {'train_size_per_class': 240, 'method': 'SMOTE'}}
        n_classes : int, optional
            클래스 수. None이면 fit()에서 자동 감지
            예: 2 (binary), 5 (multi-class)
        """
        self.n_splits = n_splits
        self.random_state = random_state
        self.T = T
        self.sampling_config = sampling_config
        
        # 클래스 수 설정 (제공되면 사용, 아니면 fit에서 자동 감지)
        self.n_classes = n_classes
        if self.n_classes is not None:
            self.is_multiclass = self.n_classes > 2
            print(f"🔍 설정된 클래스 수: {self.n_classes} (Multi-class: {self.is_multiclass})")
        else:
            self.is_multiclass = None
            print("🔍 클래스 수는 fit()에서 자동 감지됩니다.")
        
        self.y_test = None
        
        # 모델 설정 (클래스 수가 설정되어 있으면 반영)
        self.model_configs = self._get_model_configs()
        
        # 학습할 모델 선택
        if models_to_train is None:
            self.models_to_train = list(self.model_configs.keys())
        else:
            self.models_to_train = [m for m in models_to_train if m in self.model_configs]
            if not self.models_to_train:
                raise ValueError(f"사용 가능한 모델이 없습니다. 가능한 모델: {list(self.model_configs.keys())}")
        
        # 결과 저장용 딕셔너리 초기화
        self.metrics = {model: [] for model in self.models_to_train}
        self.test_metrics = {model: [] for model in self.models_to_train}
        self.feature_importances = {model: [] for model in self.models_to_train}
        self.test_proba = {model: [] for model in self.models_to_train}
        self.test_preds = {model: [] for model in self.models_to_train}
        self.fold_thresholds = {model: [] for model in self.models_to_train}
        self.shap_values_train = {model: [] for model in self.models_to_train}
        self.shap_values_test = {model: [] for model in self.models_to_train}
        
        self.fold_weights = {}
        self.weighted_avg_metrics = {}
        self.weighted_avg_test_metrics = {}
    
    def _get_model_configs(self):
        """모델 설정 반환 (클래스 수에 따라 동적으로 설정)"""
        configs = {}
        
        # 클래스 수에 따라 loss function과 eval metric 결정
        if self.n_classes is None or self.n_classes == 2:
            # Binary classification
            loss_function = 'Logloss'
            eval_metric = 'AUC'
            class_weights_list = [1, 10] if self.n_classes == 2 else None
        else:
            # Multi-class classification
            loss_function = 'MultiClass'
            eval_metric = 'MultiClass'
            class_weights_list = None  # class_weights는 dict로 전달
        
        # CatBoost 설정
        catboost_params = dict(
            iterations=1000, learning_rate=0.38577, depth=8, 
            l2_leaf_reg=9.587765, 
            subsample=0.748324, 
            bootstrap_type='Bernoulli',  # subsample 사용을 위해 명시적으로 설정
            random_strength=0.0, 
            min_data_in_leaf=59, 
            leaf_estimation_iterations=1, 
            loss_function=loss_function,
            eval_metric=eval_metric, 
            verbose=False, 
            random_seed=self.random_state
        )
        if class_weights_list is not None:
            catboost_params['class_weights'] = class_weights_list
        
        configs['CatBoost'] = {
            'class': CatBoostClassifier,
            'params': catboost_params,
            'has_shap': True
        }
        
        # XGBoost 설정
        if XGBOOST_AVAILABLE:
            xgb_params = dict(
                n_estimators=1000, learning_rate=0.1, max_depth=8,
                subsample=0.8, colsample_bytree=0.8,
                random_state=self.random_state,
                use_label_encoder=False
            )
            if self.n_classes == 2:
                xgb_params['scale_pos_weight'] = 10
                xgb_params['eval_metric'] = 'auc'
            else:
                xgb_params['eval_metric'] = 'mlogloss'
            
            configs['XGBoost'] = {
                'class': xgb.XGBClassifier,
                'params': xgb_params,
                'has_shap': True
            }
        
        # LightGBM 설정
        if LIGHTGBM_AVAILABLE:
            lgb_params = dict(
                n_estimators=1000, learning_rate=0.1, max_depth=8,
                subsample=0.8, colsample_bytree=0.8,
                random_state=self.random_state,
                verbose=-1
            )
            if self.n_classes == 2:
                lgb_params['class_weight'] = {0: 1, 1: 10}
            else:
                lgb_params['class_weight'] = 'balanced'
            
            configs['LightGBM'] = {
                'class': lgb.LGBMClassifier,
                'params': lgb_params,
                'has_shap': True
            }
        
        # Random Forest 설정
        rf_params = dict(
            n_estimators=200, max_depth=15, min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state, n_jobs=-1
        )
        if self.n_classes == 2:
            rf_params['class_weight'] = {0: 1, 1: 10}
        else:
            rf_params['class_weight'] = 'balanced'
        
        configs['RandomForest'] = {
            'class': RandomForestClassifier,
            'params': rf_params,
            'has_shap': True
        }
        
        # Gradient Boosting 설정
        configs['GradientBoosting'] = {
            'class': GradientBoostingClassifier,
            'params': dict(
                n_estimators=200, learning_rate=0.1, max_depth=8,
                min_samples_split=5, min_samples_leaf=2,
                random_state=self.random_state
            ),
            'has_shap': True
        }
        
        # Logistic Regression 설정
        lr_params = dict(
            C=1.0,
            random_state=self.random_state, max_iter=1000,
            n_jobs=-1
        )
        if self.n_classes == 2:
            lr_params['class_weight'] = {0: 1, 1: 10}
            lr_params['solver'] = 'lbfgs'
        else:
            lr_params['class_weight'] = 'balanced'
            lr_params['solver'] = 'lbfgs'
            lr_params['multi_class'] = 'multinomial'
        
        configs['LogisticRegression'] = {
            'class': LogisticRegression,
            'params': lr_params,
            'has_shap': True
        }
        
        # SVM 설정
        svm_params = dict(
            C=1.0, kernel='rbf', probability=True,
            random_state=self.random_state
        )
        if self.n_classes == 2:
            svm_params['class_weight'] = {0: 1, 1: 10}
        else:
            svm_params['class_weight'] = 'balanced'
        
        configs['SVM'] = {
            'class': SVC,
            'params': svm_params,
            'has_shap': False  # SVM은 SHAP 계산이 느림
        }
        
        # MLP (Neural Network) 설정
        configs['MLP'] = {
            'class': MLPClassifier,
            'params': dict(
                hidden_layer_sizes=(100, 50), activation='relu',
                solver='adam', alpha=0.0001, learning_rate='adaptive',
                max_iter=500, random_state=self.random_state, early_stopping=True
            ),
            'has_shap': False  # MLP는 SHAP 계산이 복잡함
        }
        
        return configs
    
    def _create_model(self, model_name):
        """모델 인스턴스 생성"""
        config = self.model_configs[model_name]
        return config['class'](**config['params'])
    
    def _get_feature_importance(self, model, model_name):
        """모델별 feature importance 추출"""
        if hasattr(model, 'feature_importances_'):
            return model.feature_importances_
        elif hasattr(model, 'get_feature_importance'):
            return model.get_feature_importance()
        else:
            return None
    
    def _get_shap_values(self, model, X, model_name):
        """SHAP values 계산"""
        try:
            config = self.model_configs.get(model_name, {})
            if not config.get('has_shap', False):
                return None
            
            # Tree-based models
            if model_name in ['CatBoost', 'XGBoost', 'LightGBM', 'RandomForest', 'GradientBoosting']:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                if isinstance(shap_values, list):
                    # Multi-class: return all classes or average
                    if self.is_multiclass:
                        # Multi-class의 경우 모든 클래스의 평균을 반환하거나 리스트로 반환
                        # 여기서는 평균을 반환 (필요시 수정 가능)
                        return np.mean(shap_values, axis=0) if len(shap_values) > 0 else shap_values
                    else:
                        return shap_values[1]  # binary classification: class 1
                return shap_values
            
            # Linear models (Logistic Regression)
            elif model_name == 'LogisticRegression':
                explainer = shap.LinearExplainer(model, X)
                shap_values = explainer.shap_values(X)
                if isinstance(shap_values, list):
                    # Multi-class: return all classes or average
                    if self.is_multiclass:
                        return np.mean(shap_values, axis=0) if len(shap_values) > 0 else shap_values
                    else:
                        return shap_values[1]  # binary classification: class 1
                return shap_values
            
        except Exception as e:
            print(f"Warning: SHAP values 계산 실패 ({model_name}): {e}")
            return None
        return None
    
    def _apply_sampling_to_fold_train(self, X_train_fold, y_train_fold):
        """
        각 fold의 train 부분에만 샘플링 적용
        Validation set은 원본 그대로 사용하므로 여기서는 train 부분만 처리
        """
        if self.sampling_config is None:
            return X_train_fold, y_train_fold
        
        # Multi-class 샘플링은 현재 binary만 지원
        if self.is_multiclass:
            print(f"    ⚠️  Multi-class 샘플링은 현재 binary classification만 지원합니다. 샘플링을 건너뜁니다.")
            return X_train_fold, y_train_fold
        
        sampling_type = self.sampling_config['type']
        params = self.sampling_config['params'].copy()
        params['random_state'] = self.random_state
        
        if sampling_type == 'downsample':
            # Downsampling: 클래스 0을 n_train_class0개로 제한
            n_train_class0 = params.get('n_train_class0')
            if n_train_class0 is None:
                # None이면 그대로 사용
                return X_train_fold, y_train_fold
            
            # 클래스별 분리
            df_train = pd.concat([X_train_fold, y_train_fold], axis=1)
            df_0 = df_train[df_train.iloc[:, -1] == 0]
            df_1 = df_train[df_train.iloc[:, -1] == 1]
            
            # 클래스 0 다운샘플링
            if len(df_0) > n_train_class0:
                df_0 = df_0.sample(n=n_train_class0, random_state=self.random_state)
            
            # 클래스 1은 그대로 사용
            df_train_final = pd.concat([df_0, df_1], axis=0).sample(frac=1, random_state=self.random_state).reset_index(drop=True)
            X_train_resampled = df_train_final.iloc[:, :-1]
            y_train_resampled = df_train_final.iloc[:, -1]
            
            return X_train_resampled, y_train_resampled
        
        elif sampling_type == 'oversample':
            # Oversampling: SMOTE 등을 사용하여 클래스 1을 오버샘플링
            train_size_per_class = params.get('train_size_per_class', 240)
            method = params.get('method', 'SMOTE')
            
            from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
            from imblearn.combine import SMOTETomek, SMOTEENN
            
            # 클래스별 분리
            df_train = pd.concat([X_train_fold, y_train_fold], axis=1)
            target_col = df_train.columns[-1]
            df_0 = df_train[df_train[target_col] == 0]
            df_1 = df_train[df_train[target_col] == 1]
            
            # 클래스 0 처리: train_size_per_class개로 맞춤 (단, 실제 데이터 크기를 초과하지 않도록)
            # 각 fold의 train 부분은 원본의 일부이므로, train_size_per_class가 실제 크기보다 클 수 있음
            target_size_0 = min(train_size_per_class, len(df_0))
            
            if len(df_0) < target_size_0:
                # 실제로는 이 경우는 발생하지 않지만 안전을 위해
                df_0_final = df_0.copy()
            elif len(df_0) > target_size_0:
                df_0_final = df_0.sample(n=target_size_0, random_state=self.random_state)
            else:
                df_0_final = df_0.copy()
            
            # 클래스 1 처리: SMOTE 등을 사용하여 train_size_per_class개로 오버샘플링
            # 클래스 1의 경우, 클래스 0과 비율을 맞추기 위해 오버샘플링
            target_size_1 = train_size_per_class
            
            if len(df_1) < target_size_1:
                # 클래스 0과 1을 합쳐서 SMOTE 적용
                df_temp = pd.concat([df_0_final, df_1], axis=0)
                X_temp = df_temp.drop(columns=[target_col])
                y_temp = df_temp[target_col]
                
                # k_neighbors 체크: 클래스 1이 너무 적으면 SMOTE가 실패할 수 있음
                k_neighbors = min(5, max(1, len(df_1) - 1))
                n_neighbors = min(5, max(1, len(df_1) - 1))
                
                method_upper = method.upper()
                try:
                    if 'SMOTEEN' in method_upper:
                        sampler = SMOTEENN(
                            sampling_strategy={0: len(df_0_final), 1: target_size_1},
                            random_state=self.random_state
                        )
                    elif 'SMOTETOMEK' in method_upper:
                        sampler = SMOTETomek(
                            sampling_strategy={0: len(df_0_final), 1: target_size_1},
                            random_state=self.random_state
                        )
                    elif 'ADASYN' in method_upper:
                        sampler = ADASYN(
                            sampling_strategy={0: len(df_0_final), 1: target_size_1},
                            random_state=self.random_state,
                            n_neighbors=n_neighbors
                        )
                    else:  # SMOTE
                        sampler = SMOTE(
                            sampling_strategy={0: len(df_0_final), 1: target_size_1},
                            random_state=self.random_state,
                            k_neighbors=k_neighbors
                        )
                    
                    X_resampled, y_resampled = sampler.fit_resample(X_temp, y_temp)
                    df_resampled = pd.concat([
                        pd.DataFrame(X_resampled, columns=X_train_fold.columns),
                        pd.Series(y_resampled, name=target_col)
                    ], axis=1)
                    
                    # 클래스별 추출
                    df_0_final = df_resampled[df_resampled[target_col] == 0]
                    df_1_final = df_resampled[df_resampled[target_col] == 1]
                    
                except Exception as e:
                    # SMOTE 실패 시 RandomOverSampler로 대체
                    print(f"    ⚠️  {method} 샘플링 실패 (클래스 1: {len(df_1)}개), RandomOverSampler로 대체: {e}")
                    ros = RandomOverSampler(
                        sampling_strategy={0: len(df_0_final), 1: target_size_1},
                        random_state=self.random_state
                    )
                    X_resampled, y_resampled = ros.fit_resample(X_temp, y_temp)
                    df_resampled = pd.concat([
                        pd.DataFrame(X_resampled, columns=X_train_fold.columns),
                        pd.Series(y_resampled, name=target_col)
                    ], axis=1)
                    df_0_final = df_resampled[df_resampled[target_col] == 0]
                    df_1_final = df_resampled[df_resampled[target_col] == 1]
                    
            elif len(df_1) > target_size_1:
                df_1_final = df_1.sample(n=target_size_1, random_state=self.random_state)
            else:
                df_1_final = df_1.copy()
            
            # 최종 train set 구성
            df_train_final = pd.concat([df_0_final, df_1_final], axis=0).sample(frac=1, random_state=self.random_state).reset_index(drop=True)
            X_train_resampled = df_train_final.drop(columns=[target_col])
            y_train_resampled = df_train_final[target_col]
            
            return X_train_resampled, y_train_resampled
        
        # 샘플링이 없거나 알 수 없는 타입인 경우 원본 반환
        return X_train_fold, y_train_fold
    
    def fit(self, X, y, X_test, y_test=None):
        """모든 모델 학습 및 평가"""
        # 클래스 수 자동 감지 (__init__에서 설정되지 않은 경우)
        if self.n_classes is None:
            unique_classes = sorted(pd.concat([y, y_test] if y_test is not None else [y]).unique())
            self.n_classes = len(unique_classes)
            self.is_multiclass = self.n_classes > 2
            
            print(f"\n🔍 자동 감지된 클래스 수: {self.n_classes}")
            print(f"   클래스: {unique_classes}")
            print(f"   Multi-class: {self.is_multiclass}")
        else:
            # __init__에서 설정된 클래스 수 확인
            unique_classes = sorted(pd.concat([y, y_test] if y_test is not None else [y]).unique())
            detected_n_classes = len(unique_classes)
            
            if detected_n_classes != self.n_classes:
                print(f"\n⚠️  경고: 설정된 클래스 수({self.n_classes})와 실제 데이터의 클래스 수({detected_n_classes})가 다릅니다.")
                print(f"   실제 클래스: {unique_classes}")
                print(f"   실제 데이터의 클래스 수({detected_n_classes})를 사용하도록 자동 조정합니다.")
                # 실제 데이터의 클래스 수로 자동 조정
                self.n_classes = detected_n_classes
                self.is_multiclass = self.n_classes > 2
            else:
                print(f"\n✅ 클래스 수 확인: {self.n_classes} (클래스: {unique_classes})")
        
        # 모델 설정 재생성 (클래스 수 반영)
        self.model_configs = self._get_model_configs()
        
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        self.y_test = y_test if y_test is not None else None
        
        # 모든 결과 초기화
        for model_name in self.models_to_train:
            self.metrics[model_name].clear()
            self.test_metrics[model_name].clear()
            self.feature_importances[model_name].clear()
            self.test_proba[model_name].clear()
            self.test_preds[model_name].clear()
            self.fold_thresholds[model_name].clear()
            self.shap_values_train[model_name].clear()
            self.shap_values_test[model_name].clear()
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            print(f"\n{'='*60}")
            print(f"Fold {fold}/{self.n_splits}")
            print(f"{'='*60}")
            
            # 원본 train/val 분할
            X_train_orig, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train_orig, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # 각 fold의 train 부분에만 샘플링 적용 (validation은 원본 그대로)
            X_train, y_train = self._apply_sampling_to_fold_train(X_train_orig, y_train_orig)
            
            print(f"  Train (원본): {len(X_train_orig)}개 → Train (샘플링 후): {len(X_train)}개")
            print(f"  Validation (원본 그대로): {len(X_val)}개")
            print(f"  Train 클래스 분포: {pd.Series(y_train).value_counts().to_dict()}")
            print(f"  Val 클래스 분포: {pd.Series(y_val).value_counts().to_dict()}")
            
            for model_name in self.models_to_train:
                print(f"\n--- {model_name} ---")
                
                # 모델 생성 및 학습
                model = self._create_model(model_name)
                model.fit(X_train, y_train)
                
                # Validation 예측
                val_proba = model.predict_proba(X_val)
                val_pred = model.predict(X_val)
                
                # Multi-class인 경우 threshold 찾기 생략
                if self.is_multiclass:
                    best_threshold = None
                    val_pred_best = val_pred
                else:
                    # Binary classification: Best threshold 찾기 (F1 기준)
                    val_proba_class1 = val_proba[:, 1]
                    thresholds = np.linspace(0, 1, 200)
                    f1s = [f1_score(y_val, (val_proba_class1 >= t).astype(int), zero_division=0, average='macro') for t in thresholds]
                    best_idx = np.argmax(f1s)
                    best_threshold = thresholds[best_idx]
                    val_pred_best = (val_proba_class1 >= best_threshold).astype(int)
                
                # Validation 메트릭 (macro average)
                val_metrics = {
                    'Accuracy': accuracy_score(y_val, val_pred_best),
                    'Precision': precision_score(y_val, val_pred_best, zero_division=0, average='macro'),
                    'Recall': recall_score(y_val, val_pred_best, zero_division=0, average='macro'),
                    'F1 Score': f1_score(y_val, val_pred_best, zero_division=0, average='macro'),
                }
                
                # ROC AUC 계산
                try:
                    if self.is_multiclass:
                        # Multi-class: ovr (one-vs-rest) 또는 ovo (one-vs-one) 사용
                        val_metrics['ROC AUC Score'] = roc_auc_score(y_val, val_proba, multi_class='ovr', average='macro')
                    else:
                        val_metrics['ROC AUC Score'] = roc_auc_score(y_val, val_proba[:, 1])
                except Exception as e:
                    print(f"    ⚠️  ROC AUC 계산 실패: {e}")
                    val_metrics['ROC AUC Score'] = np.nan
                
                if best_threshold is not None:
                    val_metrics['Best_Threshold'] = best_threshold
                
                self.metrics[model_name].append(val_metrics)
                
                # Feature importance
                feature_imp = self._get_feature_importance(model, model_name)
                if feature_imp is not None:
                    self.feature_importances[model_name].append(feature_imp)
                
                # SHAP values
                shap_train = self._get_shap_values(model, X_train, model_name)
                shap_test = self._get_shap_values(model, X_test, model_name)
                if shap_train is not None:
                    self.shap_values_train[model_name].append(shap_train)
                if shap_test is not None:
                    self.shap_values_test[model_name].append(shap_test)
                
                # Test 예측
                test_proba = model.predict_proba(X_test)
                if self.is_multiclass:
                    test_pred = model.predict(X_test)
                    test_proba_for_save = test_proba  # 전체 확률 저장
                else:
                    test_proba_class1 = test_proba[:, 1]
                    test_pred = (test_proba_class1 >= best_threshold).astype(int) if best_threshold is not None else model.predict(X_test)
                    test_proba_for_save = test_proba_class1  # binary의 경우 class 1 확률만 저장
                
                self.test_proba[model_name].append(test_proba_for_save)
                self.test_preds[model_name].append(test_pred)
                if best_threshold is not None:
                    self.fold_thresholds[model_name].append(best_threshold)
                
                # Test 메트릭 (macro average)
                if y_test is not None:
                    try:
                        test_metrics_fold = {
                            'Accuracy': accuracy_score(y_test, test_pred),
                            'Precision': precision_score(y_test, test_pred, zero_division=0, average='macro'),
                            'Recall': recall_score(y_test, test_pred, zero_division=0, average='macro'),
                            'F1 Score': f1_score(y_test, test_pred, zero_division=0, average='macro'),
                        }
                        
                        # ROC AUC 계산
                        try:
                            if self.is_multiclass:
                                test_metrics_fold['ROC AUC Score'] = roc_auc_score(y_test, test_proba, multi_class='ovr', average='macro')
                            else:
                                test_metrics_fold['ROC AUC Score'] = roc_auc_score(y_test, test_proba[:, 1])
                        except Exception as e:
                            print(f"    ⚠️  Test ROC AUC 계산 실패: {e}")
                            test_metrics_fold['ROC AUC Score'] = np.nan
                        
                        if best_threshold is not None:
                            test_metrics_fold['Best_Threshold'] = best_threshold
                    except Exception as e:
                        test_metrics_fold = {
                            'Accuracy': np.nan, 'Precision': np.nan, 'Recall': np.nan,
                            'F1 Score': np.nan, 'ROC AUC Score': np.nan,
                        }
                        if best_threshold is not None:
                            test_metrics_fold['Best_Threshold'] = best_threshold
                    self.test_metrics[model_name].append(test_metrics_fold)
                
                print(f"  Val F1: {val_metrics['F1 Score']:.4f}, Val AUC: {val_metrics['ROC AUC Score']:.4f}")
                if y_test is not None:
                    print(f"  Test F1: {test_metrics_fold['F1 Score']:.4f}, Test AUC: {test_metrics_fold['ROC AUC Score']:.4f}")
        
        # 결과 출력 (에러가 발생해도 저장은 진행되도록 try-except 처리)
        try:
            self.print_comparison_results()
        except Exception as e:
            print(f"\n⚠️  결과 출력 중 오류 발생: {e}")
            print("  (학습은 완료되었으며 결과는 저장됩니다)")
        
        return self
    
    def calc_softmax_weights(self, model_name):
        """모델별 fold weights 계산"""
        f1_scores = np.array([m['F1 Score'] for m in self.metrics[model_name]])
        exp_scores = np.exp(f1_scores / self.T)
        weights = exp_scores / np.sum(exp_scores)
        self.fold_weights[model_name] = weights
        return weights
    
    def calculate_weighted_metrics(self, model_name):
        """모델별 weighted 평균 메트릭"""
        weights = self.calc_softmax_weights(model_name)
        metric_keys = [k for k in self.metrics[model_name][0] if k != 'Best_Threshold']
        weighted_metrics = {}
        for metric in metric_keys:
            values = [m[metric] for m in self.metrics[model_name] if not np.isnan(m[metric])]
            if len(values) > 0:
                weighted_metrics[metric] = sum(w * m[metric] for w, m in zip(weights, self.metrics[model_name]) if not np.isnan(m[metric]))
            else:
                weighted_metrics[metric] = np.nan
        self.weighted_avg_metrics[model_name] = weighted_metrics
        return weighted_metrics
    
    def calculate_weighted_test_metrics(self, model_name):
        """모델별 weighted test 메트릭"""
        if len(self.test_metrics[model_name]) == 0:
            return None
        weights = self.calc_softmax_weights(model_name)
        metric_keys = [k for k in self.test_metrics[model_name][0] if k != 'Best_Threshold']
        weighted_metrics = {}
        for metric in metric_keys:
            values = [m[metric] for m in self.test_metrics[model_name] if not np.isnan(m.get(metric, np.nan))]
            if len(values) > 0:
                weighted_metrics[metric] = sum(w * m[metric] for w, m in zip(weights, self.test_metrics[model_name]) if not np.isnan(m.get(metric, np.nan)))
            else:
                weighted_metrics[metric] = np.nan
        self.weighted_avg_test_metrics[model_name] = weighted_metrics
        return weighted_metrics
    
    def print_comparison_results(self):
        """모든 모델 비교 결과 출력"""
        print("\n" + "="*80)
        print("모델 비교 결과 (Weighted Average)")
        print("="*80)
        
        # Validation 결과 비교
        print("\n[Validation Set]")
        print("-"*80)
        comparison_data = []
        for model_name in self.models_to_train:
            weighted_metrics = self.calculate_weighted_metrics(model_name)
            comparison_data.append({
                'Model': model_name,
                **weighted_metrics
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1 Score', ascending=False)
        print(comparison_df.to_string(index=False))
        
        # Test 결과 비교
        if self.y_test is not None:
            print("\n[Test Set]")
            print("-"*80)
            test_comparison_data = []
            for model_name in self.models_to_train:
                weighted_test_metrics = self.calculate_weighted_test_metrics(model_name)
                if weighted_test_metrics:
                    test_comparison_data.append({
                        'Model': model_name,
                        **weighted_test_metrics
                    })
            
            if test_comparison_data:
                test_comparison_df = pd.DataFrame(test_comparison_data)
                test_comparison_df = test_comparison_df.sort_values('F1 Score', ascending=False)
                print(test_comparison_df.to_string(index=False))
        
        # Best 모델 출력
        best_model = comparison_df.iloc[0]['Model']
        print(f"\n🏆 Best Model (Validation F1): {best_model}")
        print(f"   F1 Score: {comparison_df.iloc[0]['F1 Score']:.4f}")
        print(f"   ROC AUC: {comparison_df.iloc[0]['ROC AUC Score']:.4f}")
    
    # Getter 메서드들
    def get_val_metrics(self):
        return self.metrics
    
    def get_test_metrics(self):
        return self.test_metrics
    
    def get_feature_importances(self):
        return self.feature_importances
    
    def get_test_labels(self):
        return self.y_test
    
    def get_test_proba(self):
        return self.test_proba
    
    def get_test_preds(self):
        return self.test_preds
    
    def get_fold_thresholds(self):
        return self.fold_thresholds
    
    def get_shap_values_train(self):
        return self.shap_values_train
    
    def get_shap_values_test(self):
        return self.shap_values_test