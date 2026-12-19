import http.server
import json
import socketserver
import urllib.parse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

HOST = "127.0.0.1"
PORT = 8000

CATEGORICAL_COLS = ["Vehicle_Type", "Manufacturer_Category", "Fuel_Type"]
NUMERIC_COLS = [
    "Vehicle_Age_Years",
    "Mileage_KM",
    "Average_Daily_Distance_KM",
    "Engine_Hours",
    "Last_Service_Days_Ago",
    "Previous_Repairs_Count",
    "Engine_Temperature_C",
    "Engine_Vibration_Level",
    "Battery_Voltage",
    "Oil_Pressure",
    "Brake_Wear_Percentage",
    "Tire_Pressure_PSI",
]

DEFAULTS = {
    "Vehicle_ID": "VEH-10000",
    "Vehicle_Type": "Truck",
    "Manufacturer_Category": "Domestic",
    "Fuel_Type": "Diesel",
    "Vehicle_Age_Years": 7.8,
    "Mileage_KM": 433576.0,
    "Average_Daily_Distance_KM": 271.8,
    "Engine_Hours": 8006.5,
    "Last_Service_Days_Ago": 228.0,
    "Previous_Repairs_Count": 5.0,
    "Engine_Temperature_C": 94.1,
    "Engine_Vibration_Level": 0.48,
    "Battery_Voltage": 12.71,
    "Oil_Pressure": 37.3,
    "Brake_Wear_Percentage": 95.8,
    "Tire_Pressure_PSI": 91.2,
}

FALLBACKS = {
    "Vehicle_Age_Years": 5.5,
    "Mileage_KM": 150000.0,
    "Average_Daily_Distance_KM": 95.0,
    "Engine_Hours": 3500.0,
    "Last_Service_Days_Ago": 165.0,
    "Previous_Repairs_Count": 2.0,
    "Engine_Temperature_C": 93.0,
    "Engine_Vibration_Level": 0.48,
    "Battery_Voltage": 12.55,
    "Oil_Pressure": 39.0,
    "Brake_Wear_Percentage": 58.0,
    "Tire_Pressure_PSI": 43.0,
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Vehicle Maintenance Check</title>
  <style>
    body {
      font-family: Arial, sans-serif;
      max-width: 720px;
      margin: 30px auto;
      padding: 0 16px;
    }
    .row {
      margin-bottom: 10px;
    }
    label {
      display: inline-block;
      width: 220px;
    }
    input, select {
      padding: 4px 6px;
      width: 180px;
    }
    button {
      margin-top: 12px;
      padding: 6px 14px;
      cursor: pointer;
    }
    #output {
      margin-top: 20px;
      white-space: pre-line;
      font-weight: bold;
    }
  </style>
</head>
<body>
  <h2>Vehicle Maintenance Check (ML Model)</h2>

  <form id="form" onsubmit="event.preventDefault(); checkVehicle();">
    <div class="row">
      <label for="Vehicle_ID">Vehicle ID</label>
      <input id="Vehicle_ID" type="text" value="VEH-10000">
    </div>
    <div class="row">
      <label for="Vehicle_Type">Vehicle Type</label>
      <select id="Vehicle_Type">
        <option>Truck</option>
        <option>Van</option>
        <option>Bus</option>
        <option>Car</option>
      </select>
    </div>
    <div class="row">
      <label for="Manufacturer_Category">Manufacturer Category</label>
      <select id="Manufacturer_Category">
        <option>Domestic</option>
        <option>Asian</option>
        <option>European</option>
        <option>Commercial_OEM</option>
      </select>
    </div>
    <div class="row">
      <label for="Fuel_Type">Fuel Type</label>
      <select id="Fuel_Type">
        <option>Diesel</option>
        <option>Electric</option>
        <option>Hybrid</option>
        <option>Petrol</option>
      </select>
    </div>
    <div class="row">
      <label for="Vehicle_Age_Years">Vehicle Age (Years)</label>
      <input id="Vehicle_Age_Years" type="number" step="0.1" value="7.8">
    </div>
    <div class="row">
      <label for="Mileage_KM">Mileage (KM)</label>
      <input id="Mileage_KM" type="number" step="1" value="433576">
    </div>
    <div class="row">
      <label for="Average_Daily_Distance_KM">Avg Daily Distance (KM)</label>
      <input id="Average_Daily_Distance_KM" type="number" step="0.1" value="271.8">
    </div>
    <div class="row">
      <label for="Engine_Hours">Engine Hours</label>
      <input id="Engine_Hours" type="number" step="0.1" value="8006.5">
    </div>
    <div class="row">
      <label for="Last_Service_Days_Ago">Days Since Last Service</label>
      <input id="Last_Service_Days_Ago" type="number" step="1" value="228">
    </div>
    <div class="row">
      <label for="Previous_Repairs_Count">Previous Repairs</label>
      <input id="Previous_Repairs_Count" type="number" step="1" value="5">
    </div>
    <div class="row">
      <label for="Engine_Temperature_C">Engine Temp (C)</label>
      <input id="Engine_Temperature_C" type="number" step="0.1" value="94.1">
    </div>
    <div class="row">
      <label for="Engine_Vibration_Level">Engine Vibration</label>
      <input id="Engine_Vibration_Level" type="number" step="0.01" value="0.48">
    </div>
    <div class="row">
      <label for="Battery_Voltage">Battery Voltage</label>
      <input id="Battery_Voltage" type="number" step="0.01" value="12.71">
    </div>
    <div class="row">
      <label for="Oil_Pressure">Oil Pressure</label>
      <input id="Oil_Pressure" type="number" step="0.1" value="37.3">
    </div>
    <div class="row">
      <label for="Brake_Wear_Percentage">Brake Wear (%)</label>
      <input id="Brake_Wear_Percentage" type="number" step="0.1" value="95.8">
    </div>
    <div class="row">
      <label for="Tire_Pressure_PSI">Tire Pressure (PSI)</label>
      <input id="Tire_Pressure_PSI" type="number" step="0.1" value="91.2">
    </div>

    <button type="submit">Check</button>
    <button type="reset" onclick="document.getElementById('output').textContent = '';">Reset</button>
  </form>

  <div id="output"></div>

  <script>
    async function checkVehicle() {
      const payload = {
        Vehicle_ID: document.getElementById("Vehicle_ID").value,
        Vehicle_Type: document.getElementById("Vehicle_Type").value,
        Manufacturer_Category: document.getElementById("Manufacturer_Category").value,
        Fuel_Type: document.getElementById("Fuel_Type").value,
        Vehicle_Age_Years: document.getElementById("Vehicle_Age_Years").value,
        Mileage_KM: document.getElementById("Mileage_KM").value,
        Average_Daily_Distance_KM: document.getElementById("Average_Daily_Distance_KM").value,
        Engine_Hours: document.getElementById("Engine_Hours").value,
        Last_Service_Days_Ago: document.getElementById("Last_Service_Days_Ago").value,
        Previous_Repairs_Count: document.getElementById("Previous_Repairs_Count").value,
        Engine_Temperature_C: document.getElementById("Engine_Temperature_C").value,
        Engine_Vibration_Level: document.getElementById("Engine_Vibration_Level").value,
        Battery_Voltage: document.getElementById("Battery_Voltage").value,
        Oil_Pressure: document.getElementById("Oil_Pressure").value,
        Brake_Wear_Percentage: document.getElementById("Brake_Wear_Percentage").value,
        Tire_Pressure_PSI: document.getElementById("Tire_Pressure_PSI").value
      };

      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      document.getElementById("output").textContent =
        "Vehicle: " + data.Vehicle + "\\n" +
        "Maintenance_Required: " + data.Maintenance_Required + "\\n" +
        "Probability: " + data.Probability;
    }
  </script>
</body>
</html>
"""


def clean_num(val, key):
  if val is None or str(val).strip() == "":
    return FALLBACKS[key]
  try:
    num = float(val)
    return FALLBACKS[key] if np.isnan(num) else num
  except (ValueError, TypeError):
    return FALLBACKS[key]


def build_and_train_model():
  rng = np.random.default_rng(42)
  n = 1200

  df_train = pd.DataFrame({
      "Vehicle_Type": rng.choice(
          ["Truck", "Van", "Bus", "Car"], size=n, p=[0.3, 0.25, 0.2, 0.25]
      ),
      "Manufacturer_Category": rng.choice(
          ["Domestic", "Asian", "European", "Commercial_OEM"], size=n
      ),
      "Fuel_Type": rng.choice(
          ["Diesel", "Electric", "Hybrid", "Petrol"], size=n
      ),
      "Vehicle_Age_Years": rng.uniform(0.5, 18.0, size=n),
      "Mileage_KM": rng.uniform(5000.0, 600000.0, size=n),
      "Average_Daily_Distance_KM": rng.uniform(20.0, 400.0, size=n),
      "Engine_Hours": rng.uniform(200.0, 14000.0, size=n),
      "Last_Service_Days_Ago": rng.uniform(5.0, 450.0, size=n),
      "Previous_Repairs_Count": rng.integers(0, 10, size=n),
      "Engine_Temperature_C": rng.uniform(75.0, 118.0, size=n),
      "Engine_Vibration_Level": rng.uniform(0.1, 1.2, size=n),
      "Battery_Voltage": rng.uniform(10.8, 14.5, size=n),
      "Oil_Pressure": rng.uniform(15.0, 65.0, size=n),
      "Brake_Wear_Percentage": rng.uniform(5.0, 100.0, size=n),
      "Tire_Pressure_PSI": rng.uniform(25.0, 110.0, size=n),
  })

  # Target label generator for synthetic training data
  risk = (
      (df_train["Brake_Wear_Percentage"] >= 85).astype(float) * 1.45
      + (df_train["Brake_Wear_Percentage"] >= 65).astype(float) * 0.55
      + (df_train["Previous_Repairs_Count"] >= 5).astype(float) * 0.9
      + (df_train["Previous_Repairs_Count"] >= 3).astype(float) * 0.35
      + (
          (df_train["Mileage_KM"] >= 400000)
          | (df_train["Engine_Hours"] >= 9000)
      ).astype(float)
      * 0.85
      + (df_train["Vehicle_Age_Years"] >= 10).astype(float) * 0.55
      + (df_train["Last_Service_Days_Ago"] >= 300).astype(float) * 0.65
      + (df_train["Engine_Temperature_C"] >= 105).astype(float) * 0.8
      + (df_train["Engine_Vibration_Level"] >= 0.75).astype(float) * 0.65
      + (df_train["Oil_Pressure"] < 22).astype(float) * 0.65
      + (df_train["Battery_Voltage"] < 11.5).astype(float) * 0.45
      + df_train["Vehicle_Type"].isin(["Truck", "Bus"]).astype(float) * 0.25
      - 2.2
  )
  probs = 1.0 / (1.0 + np.exp(-risk))
  y_train = (rng.random(n) < probs).astype(int)

  preprocessor = ColumnTransformer(
      transformers=[
          (
              "cat",
              OneHotEncoder(handle_unknown="ignore"),
              CATEGORICAL_COLS,
          ),
          ("num", "passthrough", NUMERIC_COLS),
      ]
  )

  model = Pipeline(
      steps=[
          ("preprocess", preprocessor),
          (
              "clf",
              RandomForestClassifier(
                  n_estimators=150,
                  max_depth=10,
                  random_state=42,
              ),
          ),
      ]
  )
  model.fit(df_train, y_train)
  return model


MODEL = build_and_train_model()


def predict_from_dict(data):
  row = {}
  for k, v in DEFAULTS.items():
    if k in ("Vehicle_ID", "Vehicle_Type", "Manufacturer_Category", "Fuel_Type"):
      raw = str(data.get(k, v)).strip()
      row[k] = raw if raw else v
    else:
      row[k] = clean_num(data.get(k, v), k)

  df = pd.DataFrame([row])[CATEGORICAL_COLS + NUMERIC_COLS]
  prob = float(MODEL.predict_proba(df)[0][1])
  pred = int(prob >= 0.5)

  return {
      "Vehicle": str(row["Vehicle_ID"]),
      "Maintenance_Required": pred,
      "Probability": f"{prob * 100:.1f}%",
  }


class MaintenanceHandler(http.server.BaseHTTPRequestHandler):

  def do_GET(self):
    parsed = urllib.parse.urlparse(self.path)
    if parsed.path in ("/", "/index.html"):
      body = HTML_PAGE.encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
    else:
      self.send_response(404)
      self.end_headers()

  def do_POST(self):
    parsed = urllib.parse.urlparse(self.path)
    if parsed.path == "/predict":
      length = int(self.headers.get("Content-Length", 0))
      raw_body = self.rfile.read(length).decode("utf-8")
      data = json.loads(raw_body) if raw_body else {}
      result = predict_from_dict(data)
      body = json.dumps(result).encode("utf-8")

      self.send_response(200)
      self.send_header("Content-Type", "application/json; charset=utf-8")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
    else:
      self.send_response(404)
      self.end_headers()

  def log_message(self, format, *args):
    return


if __name__ == "__main__":
  with socketserver.TCPServer((HOST, PORT), MaintenanceHandler) as httpd:
    print(f"Localhost link: http://localhost:{PORT}")
    print(f"IP link:        http://{HOST}:{PORT}")
    print("Press Ctrl+C in terminal to stop the server.")
    try:
      httpd.serve_forever()
    except KeyboardInterrupt:
      print("\nServer stopped.")
