"""Crée les 5 fichiers de monitoring (supprime les faux dossiers créés par Docker)."""
import shutil
from pathlib import Path

FILES = {}

FILES["monitoring/prometheus.yml"] = r'''global:
  scrape_interval: 15s
rule_files:
  - /etc/prometheus/alerts.yml
scrape_configs:
  - job_name: docguard-api
    metrics_path: /metrics
    static_configs:
      - targets: ["api:8000"]
'''

FILES["monitoring/alerts.yml"] = r'''groups:
  - name: docguard
    rules:
      - alert: ApiDown
        expr: up{job="docguard-api"} == 0
        for: 1m
        labels: {severity: critical}
        annotations: {summary: "API DocGuard injoignable"}
      - alert: HighErrorRate
        expr: sum(increase(docguard_errors_total[5m])) > 10
        for: 2m
        labels: {severity: warning}
        annotations: {summary: "Plus de 10 erreurs en 5 minutes"}
      - alert: SlowPredictions
        expr: histogram_quantile(0.95, sum(rate(docguard_predict_seconds_bucket[5m])) by (le)) > 10
        for: 5m
        labels: {severity: warning}
        annotations: {summary: "Latence p95 superieure a 10 s"}
      - alert: ForgedShareHigh
        expr: sum(increase(docguard_predictions_total{verdict="forged"}[1h])) / sum(increase(docguard_predictions_total[1h])) > 0.8
        for: 10m
        labels: {severity: warning}
        annotations: {summary: "Plus de 80 % de documents classes falsifies : derive possible"}
      - alert: ForgedShareLow
        expr: >
          sum(increase(docguard_predictions_total{verdict="forged"}[1h]))
          / sum(increase(docguard_predictions_total[1h])) < 0.15
          and sum(increase(docguard_predictions_total[1h])) > 30
        for: 10m
        labels: {severity: warning}
        annotations: {summary: "Part classee falsifiee anormalement basse : falsifications possiblement manquees"}
'''

FILES["monitoring/grafana/provisioning/datasources/prometheus.yml"] = r'''apiVersion: 1
datasources:
  - name: Prometheus
    uid: prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
'''

FILES["monitoring/grafana/provisioning/dashboards/dashboards.yml"] = r'''apiVersion: 1
providers:
  - name: docguard
    folder: DocGuard
    type: file
    options:
      path: /var/lib/grafana/dashboards
'''

FILES["monitoring/grafana/dashboards/docguard.json"] = r'''{
  "uid": "docguard", "title": "DocGuard AI", "schemaVersion": 39, "version": 2,
  "refresh": "10s", "time": {"from": "now-15m", "to": "now"},
  "panels": [
    {"id": 1, "type": "stat", "title": "Predictions (total depuis le demarrage)", "gridPos": {"h": 4, "w": 6, "x": 0, "y": 0},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "targets": [{"refId": "A", "expr": "sum(docguard_predictions_total)"}]},
    {"id": 2, "type": "stat", "title": "Part classee falsifiee (5 min)", "gridPos": {"h": 4, "w": 6, "x": 6, "y": 0},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "fieldConfig": {"defaults": {"unit": "percentunit", "noValue": "Pas de trafic (5 min)"}},
     "targets": [{"refId": "A", "expr": "sum(increase(docguard_predictions_total{verdict=\"forged\"}[5m])) / sum(increase(docguard_predictions_total[5m]))"}]},
    {"id": 3, "type": "stat", "title": "Score moyen (5 min)", "gridPos": {"h": 4, "w": 6, "x": 12, "y": 0},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "fieldConfig": {"defaults": {"noValue": "Pas de trafic (5 min)", "decimals": 3}},
     "targets": [{"refId": "A", "expr": "sum(increase(docguard_score_sum[5m])) / sum(increase(docguard_score_count[5m]))"}]},
    {"id": 4, "type": "stat", "title": "Latence p95 (15 min)", "gridPos": {"h": 4, "w": 6, "x": 18, "y": 0},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "fieldConfig": {"defaults": {"unit": "s", "noValue": "Pas de trafic"}},
     "targets": [{"refId": "A", "expr": "histogram_quantile(0.95, sum(rate(docguard_predict_seconds_bucket[15m])) by (le))"}]},
    {"id": 5, "type": "timeseries", "title": "Predictions par minute", "gridPos": {"h": 8, "w": 12, "x": 0, "y": 4},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "targets": [{"refId": "A", "legendFormat": "{{verdict}}", "expr": "sum by (verdict) (rate(docguard_predictions_total[2m])) * 60"}]},
    {"id": 6, "type": "timeseries", "title": "Latence p50 / p95", "gridPos": {"h": 8, "w": 12, "x": 12, "y": 4},
     "datasource": {"type": "prometheus", "uid": "prometheus"}, "fieldConfig": {"defaults": {"unit": "s"}},
     "targets": [
       {"refId": "A", "legendFormat": "p50", "expr": "histogram_quantile(0.5, sum(rate(docguard_predict_seconds_bucket[5m])) by (le))"},
       {"refId": "B", "legendFormat": "p95", "expr": "histogram_quantile(0.95, sum(rate(docguard_predict_seconds_bucket[5m])) by (le))"}]},
    {"id": 7, "type": "timeseries", "title": "Distribution des scores : p50 / p90 (indicateur de derive)",
     "gridPos": {"h": 8, "w": 12, "x": 0, "y": 12}, "datasource": {"type": "prometheus", "uid": "prometheus"},
     "targets": [
       {"refId": "A", "legendFormat": "p50", "expr": "histogram_quantile(0.5, sum(rate(docguard_score_bucket[5m])) by (le))"},
       {"refId": "B", "legendFormat": "p90", "expr": "histogram_quantile(0.9, sum(rate(docguard_score_bucket[5m])) by (le))"}]},
    {"id": 8, "type": "timeseries", "title": "Erreurs par type (5 min)", "gridPos": {"h": 8, "w": 12, "x": 12, "y": 12},
     "datasource": {"type": "prometheus", "uid": "prometheus"},
     "targets": [{"refId": "A", "legendFormat": "{{kind}}", "expr": "sum by (kind) (increase(docguard_errors_total[5m]))"}]}
  ]
}
'''

for rel, content in FILES.items():
    p = Path(rel)
    if p.is_dir():                      # faux dossier créé par Docker
        shutil.rmtree(p)
        print("faux dossier supprime :", rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8", newline="\n")
    print("ecrit :", rel, p.stat().st_size, "octets")
