import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import time
from sklearn.svm import SVC

num_experiments = 100



# 读取数据集
dataset_filename = 'all_sample.csv'  # 请替换为你的数据集文件名
data = pd.read_csv(dataset_filename)

# 数据预处理
data = data.replace('?', np.nan).dropna()
data = data.apply(pd.to_numeric, errors='ignore')

# # 分离特征和目标变量
# X = data.drop("target", axis=1)
# y = data["target"]

# 初始化特征缩放器和模型
scaler = StandardScaler()
# 初始化模型
model = DecisionTreeClassifier(criterion='gini', splitter='best', max_depth=None,
                               min_samples_split=2, min_samples_leaf=1,
                               max_features=None, random_state=int(time.time()))

addmodel = SVC(kernel='linear', decision_function_shape='ovr', probability=True)
# addmodel = SVC(kernel='poly', decision_function_shape='ovr', probability=True)
# addmodel = SVC(kernel='rbf', gamma='scale', C=1.0,decision_function_shape='ovr', probability=True)
# addmodel = SVC(kernel='sigmoid', gamma='scale', C=1.0,decision_function_shape='ovr', probability=True)
# addmodel = SVC(kernel='precomputed', C=1.0,decision_function_shape='ovr', probability=True)
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=int(time.time()))

accuracy_total_scores_SVM = []
accuracy_total_scores = []
for experiments in range(num_experiments):
    indices = np.random.permutation(len(data))
    data_shuffled = data.iloc[indices]

    # 现在打乱后的数据集中分离特征和目标变量
    X = data_shuffled.drop("target", axis=1)
    y = data_shuffled["target"]
    print("第%d次实验" % experiments)
    accuracy_scores_SVM = []
    accuracy_scores = []
    for train_index, test_index in skf.split(X, y):

        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model.fit(X_train_scaled, y_train)

        y_test_pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_test_pred)
        accuracy_scores.append(accuracy)


        importance_threshold = 1e-5
        importances = model.feature_importances_
        selected_features = X.columns[(importances > importance_threshold)]
        # print(selected_features)
        X_train_SVM = X_train[selected_features]
        X_test_SVM = X_test[selected_features]

        X_train_SVM_scaled = scaler.fit_transform(X_train_SVM)
        X_test_SVM_scaled = scaler.transform(X_test_SVM)

        addmodel.fit(X_train_SVM_scaled, y_train)
        y_test_pred_SVM = addmodel.predict(X_test_SVM_scaled)
        test_accuracy = accuracy_score(y_test, y_test_pred_SVM)
        accuracy_scores_SVM.append(test_accuracy)

    print("决策树的平均准确率:", np.mean(accuracy_scores))
    accuracy_total_scores.append(np.mean(accuracy_scores))
    print("SVM的平均准确率:", np.mean(accuracy_scores_SVM))
    accuracy_total_scores_SVM.append(np.mean(accuracy_scores_SVM))

print("100次决策树的平均准确率:", np.mean(accuracy_total_scores))
print("100次SVM的平均准确率:", np.mean(accuracy_total_scores_SVM))


