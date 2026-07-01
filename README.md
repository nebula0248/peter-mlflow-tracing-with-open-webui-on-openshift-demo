# Open WebUI + MLflow on OpenShift (Demo)

This repository demonstrates how to run Open WebUI integrated with MLflow Tracing on OpenShift.

The setup enables:

- Running Open WebUI on OpenShift  
- Building a custom MLflow-enabled pipeline image inside OpenShift  
- Tracing all chat conversations in MLflow  
- Grouping conversation turns by session in the MLflow UI  

The integration uses the MLflow filter pipeline mechanism to capture and log:

- User input  
- Assistant response  
- Model name  
- Token usage  
- Session ID (mlflow.trace.session)  
- Authenticated user (mlflow.trace.user)  

---

## Architecture Overview

OpenShift runs:

- Open WebUI
- A custom Pipeline service image with MLflow installed
- MLflow server (provided by OpenShift AI)

---

## Deployment Steps

### 1. Create OpenShift Project

`oc new-project nebula0248-open-webui`

---

### 2. Create Secret for Open WebUI

`oc create secret generic open-webui-secret --namespace nebula0248-open-webui --from-literal=WEBUI_SECRET_KEY="$(openssl rand -hex 32)"`

---

### 3. Configure Custom CA (If Required)

Edit:

`open-webui-custom-ca.yaml`

Insert your custom ingress route CA certificate.

Then apply:

`oc apply -f open-webui-custom-ca.yaml`

---

### 4. Deploy Open WebUI

`oc apply -f open-webui.yaml`

---

### 5. Build MLflow Pipeline Image

Apply the build configuration:

`oc apply -f open-webui-pipeline-mlflow-build.yaml`

Wait for the OpenShift build to complete.

---

### 6. Deploy the Pipeline Service

`oc apply -f open-webui-pipeline-mlflow-deployment.yaml`

---

## Configure Open WebUI for MLflow Tracing

Once everything is running:

1. Open the Open WebUI Admin Panel  
2. Go to Settings → Connections  
3. Add a new OpenAI API connection pointing to your pipeline service  

Then:

4. Go to Settings → Pipelines  
5. Set the Pipelines listener address to your pipeline service route  
6. Upload the pipeline file  

Follow the official MLflow Open WebUI tracing guide:

https://mlflow.org/docs/latest/genai/tracing/integrations/listing/open-webui/

Important: Use the mlflow_filter_pipeline.py file from this repository  
instead of the example file from the MLflow repository.

---

## Notes

- Ensure your MLflow tracking server is reachable from OpenShift.  
- Configure the correct MLFLOW_TRACKING_URI in your pipeline deployment.  
- Use proper TLS certificates for production environments. 
- Create an experiment in your MLflow first. 
