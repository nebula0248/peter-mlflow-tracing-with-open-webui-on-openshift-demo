oc new-project nebula0248-open-webui

oc create secret generic open-webui-secret \
  --namespace nebula0248-open-webui \
  --from-literal=WEBUI_SECRET_KEY="$(openssl rand -hex 32)"

oc apply -f open-webui-custom-ca.yaml

oc apply -f open-webui.yaml
