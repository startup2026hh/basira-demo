/*
  AIoT-10  |  Machine 4 prototype  |  Wi-Fi + MQTT firmware (v4: vibration bands)

  Reads the sensors about once per second and publishes them to the platform broker:
    <MQTT_ROOT>/<MACHINE_ID>/temperature      (DHT22, degC)
    <MQTT_ROOT>/<MACHINE_ID>/humidity         (DHT22, %)
    <MQTT_ROOT>/<MACHINE_ID>/tension          (motor voltage, V)
    <MQTT_ROOT>/<MACHINE_ID>/current          (ACS712, A)
    <MQTT_ROOT>/<MACHINE_ID>/vibration_peak   (MPU6050, g, largest instant value in the window)
    <MQTT_ROOT>/<MACHINE_ID>/vibration_low    (MPU6050, g RMS below about 9 Hz)
    <MQTT_ROOT>/<MACHINE_ID>/vibration_mid    (MPU6050, g RMS about 9 to 40 Hz)
    <MQTT_ROOT>/<MACHINE_ID>/vibration_high   (MPU6050, g RMS above about 40 Hz)
    <MQTT_ROOT>/<MACHINE_ID>/vibration_rms    (MPU6050, g, all bands; published LAST in each cycle)
  Payload of each message:  {"t": seconds_since_start, "value": number}

  Board:    ESP32 Dev Module          Serial Monitor: 115200 baud
  Library:  "DHT sensor library" (Adafruit) only. MQTT is written inside this program (no extra library).

  EDIT THE 3 LINES MARKED  <-- EDIT  (Wi-Fi name, Wi-Fi password, PC address).
  The ESP32 only works with a 2.4 GHz Wi-Fi network, and the PC must be on the same network.

  IMPORTANT: start the ESP32 with the 12 V adapter UNPLUGGED (it measures the zero level of
  the current sensor at start). Plug the adapter in after READY.
*/

#include <Arduino.h>
#include <string.h>
#include <WiFi.h>
#include <Wire.h>
#include <DHT.h>

// ---------------- settings ----------------
const char* WIFI_SSID  = "YOUR_WIFI_NAME";        // <-- EDIT
const char* WIFI_PASS  = "YOUR_WIFI_PASSWORD";    // <-- EDIT
const char* MQTT_HOST  = "172.20.10.5";           // IPv4 address of the PC on the phone hotspot
const int   MQTT_PORT  = 1883;
const char* MQTT_ROOT  = "factory";               // the platform listens to factory/<machine>/<sensor>
const char* MACHINE_ID = "machine4";

// ---------------- pins ----------------
#define PIN_SDA   21
#define PIN_SCL   22
#define PIN_DHT    4
#define PIN_CUR   34
#define PIN_VOLT  35

// ---------------- constants of the hardware ----------------
const uint8_t MPU_ADDR = 0x68;
const float   DIV_RATIO_CUR  = 20.0f / (10.0f + 20.0f);  // 10k + 20k divider on the ACS712 output
const float   SENS_MV_PER_A  = 100.0f;                   // ACS712-20A: 100 mV per ampere
const float   VOLT_MODULE_X  = 5.0f;                     // the 0-25 V module divides by 5
const float   CUR_SIGN       = -1.0f;                    // see the sensor-test notes (to be confirmed with a multimeter)
const int     CUR_SAMPLES    = 500;

DHT dht(PIN_DHT, DHT22);
WiFiClient wifiClient;

// result of one vibration window (declared here, before the first function, for the Arduino IDE)
struct VibFeatures { float rms, peak, low, mid, high; };

float zeroCurrentMv = 2500.0f;
float lastTemp = NAN, lastHum = NAN;
unsigned long lastDhtMs = 0;

// ---------------- sensors ----------------
float readPinMv(int pin, int n) {
  uint32_t sum = 0;
  for (int i = 0; i < n; i++) {
    sum += analogReadMilliVolts(pin);
    delayMicroseconds(100);
  }
  return (float)sum / (float)n;
}

bool mpuInit() {
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  if (Wire.endTransmission() != 0) return false;
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C);                          // +/-2 g
  Wire.write(0x00);
  Wire.endTransmission();
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1A);                          // low-pass filter about 260 Hz
  Wire.write(0x00);
  Wire.endTransmission();
  return true;
}

bool mpuReadRaw(int16_t &x, int16_t &y, int16_t &z) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)MPU_ADDR, 6) != 6) return false;
  uint8_t hi, lo;
  hi = Wire.read(); lo = Wire.read(); x = (int16_t)((hi << 8) | lo);
  hi = Wire.read(); lo = Wire.read(); y = (int16_t)((hi << 8) | lo);
  hi = Wire.read(); lo = Wire.read(); z = (int16_t)((hi << 8) | lo);
  return true;
}

bool mpuReadRawRetry(int16_t &x, int16_t &y, int16_t &z) {
  for (int attempt = 0; attempt < 3; attempt++) {
    if (mpuReadRaw(x, y, z)) return true;
    delayMicroseconds(200);
  }
  Wire.end();
  mpuInit();
  return mpuReadRaw(x, y, z);
}

// ---- vibration features (BEGIN-BANDS) ----
const int VN = 1500;                       // samples per window: 1 kHz for 1.5 s
static int16_t rawX[VN], rawY[VN], rawZ[VN];
static float   prefix[VN + 1];


// Splits the vibration (gravity removed) with two moving averages:
//   low  = average over 51 samples          (below about 9 Hz)
//   mid  = average over 11 samples - low    (about 9 to 40 Hz)
//   high = signal - average over 11 samples (above about 40 Hz)
// All values are RMS in g, the three axes added in power.
void computeBands(const int16_t* const axis[3], int n, VibFeatures &f) {
  const int H1 = 25, H2 = 5;
  float mean[3];
  float sLow = 0, sMid = 0, sHigh = 0, sTot = 0;
  for (int a = 0; a < 3; a++) {
    float m = 0;
    for (int i = 0; i < n; i++) m += axis[a][i];
    m /= n;
    mean[a] = m;
    prefix[0] = 0;
    for (int i = 0; i < n; i++) prefix[i + 1] = prefix[i] + (axis[a][i] - m);
    for (int i = H1; i < n - H1; i++) {
      float ma1 = (prefix[i + H1 + 1] - prefix[i - H1]) / (2 * H1 + 1);
      float ma2 = (prefix[i + H2 + 1] - prefix[i - H2]) / (2 * H2 + 1);
      float y = axis[a][i] - m;
      float lo = ma1, mi = ma2 - ma1, hi = y - ma2;
      sLow += lo * lo; sMid += mi * mi; sHigh += hi * hi; sTot += y * y;
    }
  }
  int used = n - 2 * H1;
  const float k = 1.0f / 16384.0f;                 // +/-2 g range: 16384 counts per g
  f.low  = sqrtf(sLow  / used) * k;
  f.mid  = sqrtf(sMid  / used) * k;
  f.high = sqrtf(sHigh / used) * k;
  f.rms  = sqrtf(sTot  / used) * k;
  float pk = 0;
  for (int i = 0; i < n; i++) {
    float dx = axis[0][i] - mean[0], dy = axis[1][i] - mean[1], dz = axis[2][i] - mean[2];
    float m2 = dx * dx + dy * dy + dz * dz;
    if (m2 > pk) pk = m2;
  }
  f.peak = sqrtf(pk) * k;
}
// ---- (END-BANDS) ----

bool vibrationFeatures(VibFeatures &f) {
  unsigned long t0 = micros();
  for (int i = 0; i < VN; i++) {
    while ((micros() - t0) < (unsigned long)i * 1000UL) { }
    if (!mpuReadRawRetry(rawX[i], rawY[i], rawZ[i])) return false;
  }
  const int16_t* axes[3] = { rawX, rawY, rawZ };
  computeBands(axes, VN, f);
  return true;
}

// ---------------- network ----------------
void ensureWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("Wi-Fi: connecting to %s ", WIFI_SSID);
  WiFi.disconnect();                          // clean restart of a previous attempt
  delay(200);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                       // radio always on: steady behaviour of the analog inputs
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 15000) {
    delay(500);
    Serial.print(".");
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\nWi-Fi connected, ESP32 address %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\nWi-Fi: FAILED (check the name and password, and that the network is 2.4 GHz)");
  }
}

// ---- minimal MQTT 3.1.1 client (QoS 0), so that no library has to be installed ----
bool mqttSendPacket(uint8_t header, const uint8_t* body, int bodyLen) {
  uint8_t head[5];
  int h = 0;
  head[h++] = header;
  int len = bodyLen;
  do {
    uint8_t b = len % 128;
    len /= 128;
    if (len > 0) b |= 0x80;
    head[h++] = b;
  } while (len > 0);
  if (wifiClient.write(head, h) != (size_t)h) return false;
  if (bodyLen > 0 && wifiClient.write(body, bodyLen) != (size_t)bodyLen) return false;
  return true;
}

bool mqttConnect() {
  wifiClient.stop();
  if (!wifiClient.connect(MQTT_HOST, MQTT_PORT)) return false;
  const char* cid = "aiot10-machine4-esp32";
  int cidLen = strlen(cid);
  uint8_t body[64];
  int n = 0;
  body[n++] = 0x00; body[n++] = 0x04;                       // protocol name "MQTT"
  body[n++] = 'M';  body[n++] = 'Q'; body[n++] = 'T'; body[n++] = 'T';
  body[n++] = 0x04;                                         // protocol level 3.1.1
  body[n++] = 0x02;                                         // clean session
  body[n++] = 0x00; body[n++] = 60;                         // keep-alive 60 s (we publish every second)
  body[n++] = (cidLen >> 8) & 0xFF; body[n++] = cidLen & 0xFF;
  memcpy(body + n, cid, cidLen);
  n += cidLen;
  if (!mqttSendPacket(0x10, body, n)) return false;
  unsigned long t0 = millis();
  while (wifiClient.available() < 4 && millis() - t0 < 3000) delay(10);
  if (wifiClient.available() < 4) return false;
  uint8_t ack[4];
  for (int i = 0; i < 4; i++) ack[i] = wifiClient.read();
  return ack[0] == 0x20 && ack[3] == 0x00;
}

bool mqttPublish(const char* topic, const char* payload) {
  uint8_t body[200];
  int tl = strlen(topic);
  int pl = strlen(payload);
  if (2 + tl + pl > (int)sizeof(body)) return false;
  int n = 0;
  body[n++] = (tl >> 8) & 0xFF; body[n++] = tl & 0xFF;
  memcpy(body + n, topic, tl);   n += tl;
  memcpy(body + n, payload, pl); n += pl;
  return mqttSendPacket(0x30, body, n);
}

bool mqttIsConnected() {
  return wifiClient.connected();
}

void ensureMqtt() {
  if (WiFi.status() != WL_CONNECTED || mqttIsConnected()) return;
  Serial.printf("MQTT: connecting to %s:%d ... ", MQTT_HOST, MQTT_PORT);
  if (mqttConnect()) {
    Serial.println("connected");
  } else {
    wifiClient.stop();
    Serial.println("FAILED. Check the PC address, that Mosquitto is running, and the firewall rule.");
  }
}

void publishValue(const char* sensor, float v) {
  if (isnan(v) || !mqttIsConnected()) return;
  char topic[96];
  char payload[64];
  snprintf(topic, sizeof(topic), "%s/%s/%s", MQTT_ROOT, MACHINE_ID, sensor);
  snprintf(payload, sizeof(payload), "{\"t\":%lu,\"value\":%.4f}", millis() / 1000UL, v);
  if (!mqttPublish(topic, payload)) wifiClient.stop();      // reconnect at the next loop
}

// ---------------- setup / loop ----------------
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("AIoT-10 Machine 4 (Wi-Fi + MQTT)");

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_CUR, ADC_11db);
  analogSetPinAttenuation(PIN_VOLT, ADC_11db);

  dht.begin();
  if (mpuInit()) Serial.println("MPU6050: found");
  else           Serial.println("MPU6050: NOT FOUND (check SDA = D21, SCL = D22, VCC = 3V3, GND)");

  ensureWifi();
  ensureMqtt();

  // zero level of the current sensor, measured AFTER the Wi-Fi is on (the radio shifts the analog readings)
  delay(1000);
  float pinMv = readPinMv(PIN_CUR, 3000);
  zeroCurrentMv = pinMv / DIV_RATIO_CUR;
  Serial.printf("ACS712 zero level: %.0f mV\n", zeroCurrentMv);
  Serial.println("READY. You can plug the 12 V adapter now.");
  Serial.println("temp_C  hum_%  current_A  voltage_V  vib_low   vib_mid   vib_high  vib_rms   vib_peak  sent");
}

void loop() {
  ensureWifi();
  ensureMqtt();
  while (wifiClient.available()) wifiClient.read();         // discard anything the broker sends

  if (millis() - lastDhtMs >= 2000) {
    lastDhtMs = millis();
    float t = dht.readTemperature();
    float h = dht.readHumidity();
    if (!isnan(t)) lastTemp = t;
    if (!isnan(h)) lastHum = h;
  }

  float curPinMv   = readPinMv(PIN_CUR, CUR_SAMPLES);
  float curMv      = curPinMv / DIV_RATIO_CUR;
  float sensMvPerA = SENS_MV_PER_A * (zeroCurrentMv / 2500.0f);
  float current_A  = CUR_SIGN * (curMv - zeroCurrentMv) / sensMvPerA;

  float voltPinMv = readPinMv(PIN_VOLT, 200);
  float voltage_V = voltPinMv * VOLT_MODULE_X / 1000.0f;

  VibFeatures vf;
  bool vibOk = vibrationFeatures(vf);

  // vibration_rms is published LAST: the recorder and the platform use it as the end-of-cycle signal
  publishValue("temperature", lastTemp);
  publishValue("humidity", lastHum);
  publishValue("tension", voltage_V);
  publishValue("current", current_A);
  if (vibOk) {
    publishValue("vibration_peak", vf.peak);
    publishValue("vibration_low", vf.low);
    publishValue("vibration_mid", vf.mid);
    publishValue("vibration_high", vf.high);
    publishValue("vibration_rms", vf.rms);
  }

  Serial.printf("%6.1f  %5.1f  %9.3f  %9.2f  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f  %s\n",
                lastTemp, lastHum, current_A, voltage_V,
                vibOk ? vf.low : NAN, vibOk ? vf.mid : NAN, vibOk ? vf.high : NAN,
                vibOk ? vf.rms : NAN, vibOk ? vf.peak : NAN,
                mqttIsConnected() ? "yes" : "NO");
  delay(50);
}
