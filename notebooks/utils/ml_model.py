import random, numpy as np, torch

def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_global_seed(42)


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score
)

# ML models
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
from tqdm import tqdm


class MultiTaskTrainer:
    def __init__(self, X, y_updrs, y_task, random_state=42, n_estimators=500, epoch=100, lr=0.05, n_jobs=-1):
        self.n_estimators = n_estimators
        self.epoch = epoch
        self.lr = lr
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.device = "cpu"
        self.X = X
        self.y_updrs = y_updrs
        self.y_task = y_task

        # Label encoding
        self.le = LabelEncoder()
        self.y_task_enc = self.le.fit_transform(self.y_task)

        # ---------------------- 1️⃣ Train/Test Split ----------------------
        self.X_train_reg, self.X_test_reg, self.y_train_reg, self.y_test_reg = train_test_split(
            self.X, self.y_updrs, test_size=0.2, random_state=self.random_state
        )
        self.X_train_cls, self.X_test_cls, self.y_train_cls, self.y_test_cls = train_test_split(
            self.X, self.y_task_enc, test_size=0.2, random_state=self.random_state, stratify=self.y_task_enc
        )

        # ---------------------- 2️⃣ Feature Scaling ----------------------
        self.scaler = StandardScaler()
        self.X_train_reg = self.scaler.fit_transform(self.X_train_reg)
        self.X_test_reg = self.scaler.transform(self.X_test_reg)
        self.X_train_cls = self.scaler.transform(self.X_train_cls)
        self.X_test_cls = self.scaler.transform(self.X_test_cls)

        print(f"데이터 분리 완료 ✅ (StandardScaler 적용)")
        print(f"Regression ▶ Train/Test: {len(self.X_train_reg)} / {len(self.X_test_reg)}")
        print(f"Classification ▶ Train/Test: {len(self.X_train_cls)} / {len(self.X_test_cls)}")
        print("-" * 60)


    # ------------------- 결과 출력 -------------------
    def print_reg_results(self, y_test, y_pred, model_name):
        residuals = y_test - y_pred
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        std = np.std(residuals)

        df = pd.DataFrame({
            "Y_GT": np.round(y_test, 3),
            "Y_PRED": np.round(y_pred, 3)
        })
        print(f"\n🎯 Regression ({model_name})")
        print(df.head(10).to_string(index=False))
        print(f"📈 R²: {r2_score(y_test, y_pred):.3f} | MAE: {mean_absolute_error(y_test, y_pred):.3f} | RMSE: {rmse:.3f} | STD: {std:.3f}")
        print("-" * 60)

    def print_cls_results(self, y_test, y_pred, model_name):
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        df = pd.DataFrame({
            "Y_GT (True Task)": self.le.inverse_transform(y_test),
            "Y_PRED (Predicted Task)": self.le.inverse_transform(y_pred)
        })
        print(f"\n🧩 Classification ({model_name})")
        print(df.head(10).to_string(index=False))
        print(f"📊 Accuracy: {accuracy_score(y_test, y_pred):.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
        print("=" * 60)

    # ------------------- 모델 세트 -------------------
    def get_models(self):
        return {
            "Linear": (
                LinearRegression(),
                LogisticRegression(max_iter=self.epoch)
            ),
            "Ridge": (
                Ridge(alpha=1.0),
                LogisticRegression(max_iter=self.epoch)
            ),
            "SVM": (
                SVR(kernel="rbf", C=1.0, epsilon=0.1),
                SVC(kernel="rbf", C=1.0)
            ),
            "RandomForest": (
                RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs),
                RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
            ),
            "GradientBoosting": (
                GradientBoostingRegressor(random_state=self.random_state),
                GradientBoostingClassifier(random_state=self.random_state)
            ),
            
            "CatBoost": (
                CatBoostRegressor(
                    iterations=self.n_estimators,
                    learning_rate=self.lr,
                    random_state=self.random_state,
                    depth=6,
                    verbose=0,
                    thread_count=self.n_jobs,
                    loss_function='RMSE'
                ),
                CatBoostClassifier(
                    iterations=self.n_estimators,
                    learning_rate=self.lr,
                    random_state=self.random_state,
                    depth=6,
                    verbose=0,
                    thread_count=self.n_jobs,
                    loss_function='MultiClass'
                )
            ),
            "MLP": (
                MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=self.epoch, random_state=self.random_state),
                MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=self.epoch, random_state=self.random_state)
            )
        }

    # ------------------- 학습 루프 -------------------
    def run_all(self, printf=True):
        models = self.get_models()
        results = []

        for name, (reg, clf) in tqdm(models.items(), desc="모델별 진행", ncols=80,
                                     bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):
            if printf:
                print(f"\n🚀 {name} 모델 학습 시작... (CPU)")
                print("-" * 60)
            
            # 학습
            # 회귀
            reg.fit(self.X_train_reg, self.y_train_reg)
            y_pred_reg = np.array(reg.predict(self.X_test_reg)).ravel()
            y_pred_reg = np.minimum(np.maximum(0, reg.predict(self.X_test_reg)), 4)
            
            # 분류
            clf.fit(self.X_train_cls, self.y_train_cls)
            y_pred_cls = np.array(clf.predict(self.X_test_cls)).ravel()

            # DataFrame 생성 시 flatten 적용
            reg_df = pd.DataFrame({
                "y_true": np.ravel(self.y_test_reg),
                "y_pred": np.ravel(y_pred_reg)
            })

            cls_df = pd.DataFrame({
                "y_true": np.ravel(self.y_test_cls),
                "y_pred": np.ravel(y_pred_cls)
            })
    
            
            # 회귀 메트릭
            residuals = self.y_test_reg - y_pred_reg
            r2 = r2_score(self.y_test_reg, y_pred_reg)
            mae = mean_absolute_error(self.y_test_reg, y_pred_reg)
            rmse = np.sqrt(mean_squared_error(self.y_test_reg, y_pred_reg))
            std = np.std(residuals)
            
            if printf:
                self.print_reg_results(self.y_test_reg, y_pred_reg, name)

            # 분류 메트릭
            acc = accuracy_score(self.y_test_cls, y_pred_cls)
            precision = precision_score(self.y_test_cls, y_pred_cls, average='weighted', zero_division=0)
            recall = recall_score(self.y_test_cls, y_pred_cls, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test_cls, y_pred_cls, average='weighted', zero_division=0)
            
            if printf:
                self.print_cls_results(self.y_test_cls, y_pred_cls, name)

            y_pred_cls = np.array(y_pred_cls).ravel()
            y_pred_reg = np.array(y_pred_reg).ravel()

            results.append({
                "Model": name,
                # --- Regression Metrics ---
                "R2": round(r2, 3),         # 결정계수 (회귀 성능 평가지표, 1에 가까울수록 예측이 실제값과 잘 맞음)
                "MAE": round(mae, 3),       # 평균 절대 오차 (작을수록 실제값과 오차가 적음)
                "RMSE": round(rmse, 3),     # 평균 제곱근 오차 (MAE와 비슷하나, 큰 오차에 더 민감함. 작을수록 좋음)

                # --- Classification Metrics ---
                "Accuracy": round(acc, 3),  # 정확도 (전체 샘플 중 맞춘 비율, 높을수록 많음)
                "F1": round(f1, 3),         # F1 점수 (정밀도와 재현율의 조화 평균, 1에 가까울수록 분류 성능이 좋음)

                # --- Optional for supplementary material ---
                "reg_df": reg_df,
                "cls_df": cls_df
            })



        df_result = pd.DataFrame(results).sort_values("R2", ascending=False)
        if printf:
            print("\n📊 전체 모델 비교 결과 요약 (소수점 3자리)")
            print(df_result.to_string(index=False))
        return df_result



import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.base import BaseEstimator, RegressorMixin

# ML models
from sklearn.linear_model import Ridge, LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from catboost import CatBoostRegressor, CatBoostClassifier
from tqdm import tqdm


# ===============================
# 🧩 ReLU6 기반 Bounded Regressor
# ===============================
class ReLU6BoundedRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, base_regressor, lower=0.0, upper=4.0):
        self.base_regressor = base_regressor
        self.lower = lower
        self.upper = upper
        self.scale = upper - lower

    def fit(self, X, y):
        # y를 [0, 4]로 클리핑 후 [0, 1]로 정규화
        y_clipped = np.clip(y, self.lower, self.upper)
        y_scaled = (y_clipped - self.lower) / self.scale
        self.base_regressor.fit(X, y_scaled)
        return self

    def predict(self, X):
        # 모델 예측 → [0, 1] → ReLU6 적용 후 [0, 4] 복원
        y_pred = self.base_regressor.predict(X)
        y_pred = np.maximum(0, np.minimum(1, y_pred))  # ReLU6 유사
        return y_pred * self.scale + self.lower


# ===============================
# ⚙️ ReLU6MultiTaskTrainer
# ===============================
class ReLU6MultiTaskTrainer:
    def __init__(self, X, y_updrs, y_task, random_state=42, n_estimators=500, epoch=100, lr=0.05, n_jobs=-1):
        self.n_estimators = n_estimators
        self.epoch = epoch
        self.lr = lr
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.device = "cpu"
        self.X = X
        self.y_updrs = y_updrs
        self.y_task = y_task

        # Label encoding
        self.le = LabelEncoder()
        self.y_task_enc = self.le.fit_transform(self.y_task)

        # Train/Test split
        self.X_train_reg, self.X_test_reg, self.y_train_reg, self.y_test_reg = train_test_split(
            self.X, self.y_updrs, test_size=0.2, random_state=self.random_state
        )
        self.X_train_cls, self.X_test_cls, self.y_train_cls, self.y_test_cls = train_test_split(
            self.X, self.y_task_enc, test_size=0.2, random_state=self.random_state, stratify=self.y_task_enc
        )

        print(f"데이터 분리 완료 ✅")
        print(f"GPU 사용 여부: {self.device.upper()} (모든 모델 CPU 처리)")
        print(f"Regression ▶ Train/Test: {len(self.X_train_reg)} / {len(self.X_test_reg)}")
        print(f"Classification ▶ Train/Test: {len(self.X_train_cls)} / {len(self.X_test_cls)}")
        print("-" * 60)

    # ------------------- 결과 출력 -------------------
    def print_reg_results(self, y_test, y_pred, model_name):
        residuals = y_test - y_pred
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        std = np.std(residuals)
        print(f"\n🎯 Regression ({model_name})")
        print(pd.DataFrame({
            "Y_GT": np.round(y_test, 3),
            "Y_PRED": np.round(y_pred, 3)
        }).head(10).to_string(index=False))
        print(f"📈 R²: {r2_score(y_test, y_pred):.3f} | MAE: {mean_absolute_error(y_test, y_pred):.3f} | RMSE: {rmse:.3f} | STD: {std:.3f}")
        print("-" * 60)

    def print_cls_results(self, y_test, y_pred, model_name):
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        print(f"\n🧩 Classification ({model_name})")
        print(pd.DataFrame({
            "Y_GT (True Task)": self.le.inverse_transform(y_test),
            "Y_PRED (Predicted Task)": self.le.inverse_transform(y_pred)
        }).head(10).to_string(index=False))
        print(f"📊 Accuracy: {accuracy_score(y_test, y_pred):.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
        print("=" * 60)

    # ------------------- 모델 세트 -------------------
    def get_models(self):
        return {
            "Linear": (
                ReLU6BoundedRegressor(LinearRegression()),
                LogisticRegression(max_iter=self.epoch)
            ),
            "Ridge": (
                ReLU6BoundedRegressor(Ridge(alpha=1.0)),
                LogisticRegression(max_iter=self.epoch)
            ),
            "SVM": (
                ReLU6BoundedRegressor(SVR(kernel="rbf", C=1.0, epsilon=0.1)),
                SVC(kernel="rbf", C=1.0)
            ),
            "RandomForest": (
                ReLU6BoundedRegressor(RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)),
                RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs)
            ),
            # "GradientBoosting": (
            #     ReLU6BoundedRegressor(GradientBoostingRegressor(random_state=self.random_state)),
            #     GradientBoostingClassifier(random_state=self.random_state)
            # ),
            "CatBoost": (
                ReLU6BoundedRegressor(CatBoostRegressor(
                    iterations=self.n_estimators,
                    learning_rate=self.lr,
                    random_state=self.random_state,
                    depth=6,
                    verbose=0,
                    thread_count=self.n_jobs,
                    loss_function='RMSE'
                )),
                CatBoostClassifier(
                    iterations=self.n_estimators,
                    learning_rate=self.lr,
                    random_state=self.random_state,
                    depth=6,
                    verbose=0,
                    thread_count=self.n_jobs,
                    loss_function='MultiClass'
                )
            ),
            "MLP": (
                ReLU6BoundedRegressor(MLPRegressor(hidden_layer_sizes=(256, 128), max_iter=self.epoch, random_state=self.random_state)),
                MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=self.epoch, random_state=self.random_state)
            )
        }

    # ------------------- 학습 루프 -------------------
    def run_all(self, printf=True):
        models = self.get_models()
        results = []

        for name, (reg, clf) in tqdm(models.items(), desc="모델별 진행", ncols=80):
            if printf:
                print(f"\n🚀 {name} 모델 학습 시작... (CPU)")
                print("-" * 60)

            # 회귀 학습 및 예측
            reg.fit(self.X_train_reg, self.y_train_reg)
            y_pred_reg = reg.predict(self.X_test_reg)

            # 분류 학습 및 예측
            clf.fit(self.X_train_cls, self.y_train_cls)
            y_pred_cls = clf.predict(self.X_test_cls)

            # 회귀 메트릭 계산
            residuals = self.y_test_reg - y_pred_reg
            r2 = r2_score(self.y_test_reg, y_pred_reg)
            mae = mean_absolute_error(self.y_test_reg, y_pred_reg)
            rmse = np.sqrt(mean_squared_error(self.y_test_reg, y_pred_reg))
            std = np.std(residuals)
            if printf:
                self.print_reg_results(self.y_test_reg, y_pred_reg, name)

            # 분류 메트릭 계산
            acc = accuracy_score(self.y_test_cls, y_pred_cls)
            f1 = f1_score(self.y_test_cls, y_pred_cls, average='weighted', zero_division=0)
            if printf:
                self.print_cls_results(self.y_test_cls, y_pred_cls, name)

            results.append({
                "Model": name,
                "R2": round(r2, 3),
                "MAE": round(mae, 3),
                "RMSE": round(rmse, 3),
                "STD": round(std, 3),
                "Accuracy": round(acc, 3),
                "F1": round(f1, 3),

                # ✅ 여기서 flatten 보장
                "reg_df": pd.DataFrame({
                    "y_true": np.ravel(self.y_test_reg),
                    "y_pred": np.ravel(y_pred_reg)
                }),
                "cls_df": pd.DataFrame({
                    "y_true": np.ravel(self.y_test_cls),
                    "y_pred": np.ravel(y_pred_cls)
                })
            })

        df_result = pd.DataFrame(results).sort_values("R2", ascending=False)
        if printf:
            print("\n📊 전체 모델 비교 결과 요약 (ReLU6 Bounded Regression)")
            print(df_result.to_string(index=False))
        return df_result


# ******************** Classifier Model ********************
class ClassifierTrainer:
    """
    y_updrs_major: 0~4점 사이의 정수형 라벨을 분류하는 Classifier 전용 트레이너
    X: 입력 feature (shape: [n_samples, n_features])
    y_updrs_major: 0~4 정수 라벨 (회귀 아님)
    """
    def __init__(self, X, y_updrs_major, random_state=42, n_estimators=500, epoch=100, lr=0.05, n_jobs=-1):
        self.n_estimators = n_estimators
        self.epoch = epoch
        self.lr = lr
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.device = "cpu"
        self.X = X
        self.y_updrs_major = np.asarray(y_updrs_major).astype(int)  # 반드시 정수

        # 0~4 점 중 실제 존재하는 클래스만 encoding
        self.le = LabelEncoder()
        self.y_cls_enc = self.le.fit_transform(self.y_updrs_major)

        # Split
        (
            self.X_train, self.X_test,
            self.y_train, self.y_test
        ) = train_test_split(
            self.X, self.y_cls_enc, test_size=0.2,
            random_state=self.random_state,
            stratify=self.y_cls_enc
        )

        # ✅ Feature Scaling (훈련 데이터로 fit, 검증 데이터로 transform)
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        print(f"데이터 분리 완료 ✅ (StandardScaler 적용)")
        print(f"Classification ▶ Train/Test: {len(self.X_train)} / {len(self.X_test)}")
        print("-" * 60)
        
    def print_cls_results(self, y_test, y_pred, model_name):
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

        df = pd.DataFrame({
            "Y_GT (True Score)": self.le.inverse_transform(y_test),
            "Y_PRED (Predicted Score)": self.le.inverse_transform(y_pred)
        })
        print(f"\n🧩 Classification ({model_name})")
        print(df.head(10).to_string(index=False))
        print(f"📊 Accuracy: {accuracy_score(y_test, y_pred):.3f} | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}")
        print("=" * 60)

    def get_models(self):
        return {
            "LogisticRegression": LogisticRegression(max_iter=self.epoch),
            "SVC": SVC(kernel="rbf", C=1.0, probability=True),
            "RandomForest": RandomForestClassifier(n_estimators=self.n_estimators, random_state=self.random_state, n_jobs=self.n_jobs),
            "GradientBoosting": GradientBoostingClassifier(random_state=self.random_state),
            # "CatBoost": CatBoostClassifier(
            #     iterations=self.n_estimators,
            #     learning_rate=self.lr,
            #     random_state=self.random_state,
            #     depth=6,
            #     verbose=0,
            #     thread_count=self.n_jobs,
            #     loss_function='MultiClass'
            # ),
            "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=self.epoch, random_state=self.random_state)
        }

    def run_all(self, printf=True):
        models = self.get_models()
        results = []

        for name, clf in tqdm(models.items(), desc="Classifier별 진행", ncols=80,
                              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):
            if printf:
                print(f"\n🚀 {name} 모델 학습 시작... (CPU)")
                print("-" * 60)

            clf.fit(self.X_train, self.y_train)
            y_pred = np.array(clf.predict(self.X_test)).ravel()

            acc = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(self.y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(self.y_test, y_pred, average='weighted', zero_division=0)

            cls_df = pd.DataFrame({
                "y_true": self.le.inverse_transform(self.y_test),
                "y_pred": self.le.inverse_transform(y_pred)
            })

            if printf:
                self.print_cls_results(self.y_test, y_pred, name)

            results.append({
                "Model": name,
                "Accuracy": round(acc, 3),
                "Precision": round(precision, 3),
                "Recall": round(recall, 3),
                "F1": round(f1, 3),
                "cls_df": cls_df
            })

        df_result = pd.DataFrame(results).sort_values("F1", ascending=False)
        if printf:
            print("\n📊 전체 분류 모델 비교 결과 요약 (소수점 3자리)")
            print(df_result.to_string(index=False))
        return df_result

