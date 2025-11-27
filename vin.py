import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from matplotlib.colors import ListedColormap
x, y = pd.read_csv(r"D:\sanketh . v\Social_Network_Ads.csv").iloc[:, 2:4].values, pd.read_csv(r"D:\sanketh . v\Social_Network_Ads.csv").iloc[:, 4].values
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=.25, random_state=0)
sc = StandardScaler(); X_train = sc.fit_transform(X_train); X_test = sc.transform(X_test)
clf = RandomForestClassifier(n_estimators=100, criterion='entropy', random_state=0).fit(X_train, y_train)
print(confusion_matrix(y_test, clf.predict(X_test)))
x1, x2 = np.meshgrid(np.arange(X_train[:,0].min()-1, X_train[:,0].max()+1, .01),
                     np.arange(X_train[:,1].min()-1, X_train[:,1].max()+1, .01))
Z = clf.predict(np.c_[x1.ravel(), x2.ravel()]).reshape(x1.shape)
plt.contourf(x1, x2, Z, alpha=.75, cmap=ListedColormap(('purple','green')))
for j in np.unique(y_train): plt.scatter(X_train[y_train==j,0], X_train[y_train==j,1], label=j)
plt.title("Random Forest (Training set)"); plt.xlabel("Age"); plt.ylabel("Salary"); plt.legend();
plt.show()