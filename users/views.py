from django.shortcuts import render
from django.conf import settings
from users.forms import PredictionForm
import joblib
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
from django.contrib import messages
from users.models import UserRegistrationModel
from .models import UserRegistrationModel
from django.shortcuts import render, redirect
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc)



def UserRegisterActions(request):
    if request.method == 'POST':
        user = UserRegistrationModel(
            name=request.POST['name'],
            loginid=request.POST['loginid'],
            password=request.POST['password'],
            mobile=request.POST['mobile'],
            email=request.POST['email'],
            locality=request.POST['locality'],
            address=request.POST['address'],
            city=request.POST['city'],
            state=request.POST['state'],
            status='waiting'
        )
        user.save()
        messages.success(request,"Registration successful!")
    return render(request, 'UserRegistrations.html') 


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                data = {'loginid': loginid}
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})


def index(request):
    return render(request,"index.html")


def ViewDataset(request):
    dataset = os.path.join(settings.MEDIA_ROOT, 'Placement_Data_Full_Class.csv')
    import pandas as pd
    df = pd.read_csv(dataset, nrows=100)
    df = df.to_html(index=None)
    return render(request, 'users/viewData.html', {'data': df})

MODEL_DIR = "models/"
GRAPH_DIR = "static/graphs/"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

def training(request):
    
    df = pd.read_csv("media\Placement_Data_Full_Class.csv")
    df.drop(['sl_no', 'salary'], axis=1, inplace=True)
    X = df.drop('status', axis=1)
    y = df['status']

    label_encoders = {}
    for col in X.select_dtypes(include='object').columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le

    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=target_encoder.classes_, output_dict=True)
        results.append({'name': name, 'accuracy': acc, 'report': report})
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_encoder.classes_)
        disp.plot(cmap='Purples')
        plt.title(f'{name} Confusion Matrix')
        plt.savefig(os.path.join(GRAPH_DIR, f'{name}_confusion.png'))
        plt.close()

        # ROC
        if hasattr(model, "predict_proba"):
            y_scores = model.predict_proba(X_test)[:, 1]
        else:
            y_scores = model.decision_function(X_test)
        fpr, tpr, _ = roc_curve(y_test, y_scores)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend(); plt.grid()
    plt.title("ROC Curve")
    plt.savefig(os.path.join(GRAPH_DIR, "roc_curve.png"))
    plt.close()

    # Learning curve for best model (Random Forest)
    best_model = models['Random Forest']
    train_sizes, train_scores, test_scores = learning_curve(best_model, X, y, cv=5, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 5))
    plt.plot(train_sizes, train_scores.mean(axis=1), label='Training')
    plt.plot(train_sizes, test_scores.mean(axis=1), label='Validation')
    plt.title("Random Forest Learning Curve")
    plt.legend(); plt.grid()
    plt.savefig(os.path.join(GRAPH_DIR, "learning_curve.png"))
    plt.close()

    # Save model and encoders
    joblib.dump(best_model, os.path.join(MODEL_DIR, "rf_model.pkl"))
    joblib.dump(label_encoders, os.path.join(MODEL_DIR, "label_encoders.pkl"))
    joblib.dump(target_encoder, os.path.join(MODEL_DIR, "target_encoder.pkl"))

    return render(request, 'users/accuracy.html', {'results': results})




from users.forms import PredictionForm
def prediction(request):
    form = PredictionForm(request.POST or None)
    prediction = None

    if request.method == 'POST' and form.is_valid():
        model = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
        label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
        target_encoder = joblib.load(os.path.join(MODEL_DIR, "target_encoder.pkl"))

        user_data = pd.DataFrame([form.cleaned_data])

        for col in user_data.select_dtypes(include='object').columns:
            if col in label_encoders:
                le = label_encoders[col]
                user_data[col] = user_data[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else 0)

        pred = model.predict(user_data)[0]
        prediction = target_encoder.inverse_transform([pred])[0]

    return render(request, 'users/prediction.html', {'form': form, 'prediction': prediction})

    