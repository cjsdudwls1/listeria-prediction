@echo off
cd /d "%~dp0"
start http://127.0.0.1:5001
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
