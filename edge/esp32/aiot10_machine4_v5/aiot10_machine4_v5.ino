/*
  AIoT-10  |  Machine 4 prototype  |  Wi-Fi + MQTT firmware (v5: no long freezes)

  Same sensors and same MQTT topics as v4:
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

  What is new in v5 (the ESP32 froze for 1 to 2 minutes with v4):
    1. All the messages of one cycle are sent with ONE network write (v4 made 18 small writes,
       and every write can wait up to 10 s when the Wi-Fi link is bad).
    2. Watchdog: if the program is stuck for more than 20 s, the ESP32 restarts itself, and after the
       restart it prints in which stage it was stuck.
    3. A connection whose send takes more than 3 s is closed and opened again.
    4. The last column of the Serial Monitor (net_ms) shows how long the send took.

  Board:    ESP32 Dev Module          Serial Monitor: 115200 baud
  Library:  "DHT sensor library" (Adafruit) only. MQTT is written inside this program (no extra library).

  EDIT THE 3 LINES MARKED  <-- EDIT  if the Wi-Fi name, password or PC address change.
  The ESP32 only works with a 2.4 GHz Wi-Fi network, and the PC must be on the same network.

  IMPORTANT: start the ESP32 with the 12 V adapter UNPLUGGED (it measures the zero level of
  the current sensor at start). Plug the adapter in after READY.
*/

#include <Arduino.h>
#include <string.h>
#include <WiFi.h>
#include <Wire.h>
#include <DHT.h>
#include <esp_system.h>
#include <esp_task_wdt.h>

// ---------------- settings ----------------
const char* WIFI_SSID  = "iPhone Natsu";          // <-- EDIT
const char* WIFI_PASS  = "33333333";              // <-- EDIT
const char* MQTT_HOST  = "172.20.10.5";           // <-- EDIT  IPv4 address of the PC on the phone hotspot
const int   MQTT_PORT  = 1883;
const char* MQTT_ROOT  = "factory";               // the platform listens to factory/<machine>/<sensor>
const char* MACHINE_ID = "machine4";

const int           WDT_SECONDS  = 20;            // stuck for longer than this -> the ESP32 restarts itself
const unsigned long SLOW_SEND_MS = 3000;          // a send slower than this -> the connection is reopened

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

// stages of one cycle (used to say where the program was stuck)
#define ST_START      0
#define ST_WIFI       1
#define ST_MQTT       2
#define ST_SENSORS    3
#define ST_VIBRATION  4
#define ST_SEND       5
#define ST_COUNT      6
const char* const STAGE_NAME[ST_COUNT] = { "start", "wifi", "mqtt", "dht / analog inputs", "vibration window", "send" };

// these 3 values survive a restart of the ESP32 (watchdog, crash), but not a power-off
RTC_NOINIT_ATTR uint8_t  rtcStage;
RTC_NOINIT_ATTR float    rtcZeroMv;
RTC_NOINIT_ATTR uint32_t rtcMagic;
const uint32_t ZERO_MAGIC = 0xA10710C1;

DHT dht(PIN_DHT, DHT22);
WiFiClient wifiClient;

// result of one vibration window (declared here, before the first function, for the Arduino IDE)
struct VibFeatures { float rms, peak, low, mid, high; };

float zeroCurrentMv = 2500.0f;
float lastTemp = NAN, lastHum = NAN;
unsigned long lastDhtMs = 0;
bool wdtActive = false;

// all the MQTT messages of one cycle are collected here, then sent with ONE write
static uint8_t sendBuf[1024];
static int     sendLen = 0;

// ---------------- watchdog and stages ----------------
void kick() {
  if (wdtActive) esp_task_wdt_reset();
}

void setStage(uint8_t s) {
  rtcStage = s;
  kick();
}

void startWatchdog() {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
  esp_task_wdt_config_t cfg;
  cfg.timeout_ms = WDT_SECONDS * 1000;
  cfg.idle_core_mask = 0;
  cfg.trigger_panic = true;
  if (esp_task_wdt_reconfigure(&cfg) != ESP_OK) esp_task_wdt_init(&cfg);
#else
  esp_task_wdt_init(WDT_SECONDS, true);
#endif
  esp_task_wdt_add(NULL);
  wdtActive = true;
}

const char* resetName(esp_reset_reason_t r) {
  switch (r) {
    case ESP_RST_POWERON:   return "power-on or USB";
    case ESP_RST_SW:        return "software reset";
    case ESP_RST_PANIC:     return "crash (panic)";
    case ESP_RST_INT_WDT:   return "interrupt watchdog (the program hung)";
    case ESP_RST_TASK_WDT:  return "task watchdog (the program hung)";
    case ESP_RST_WDT:       return "other watchdog (the program hung)";
    case ESP_RST_BROWNOUT:  return "BROWNOUT (power supply dip)";
    case ESP_RST_DEEPSLEEP: return "deep sleep";
    default:                return "other";
  }
}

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
    kick();
  }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\nWi-Fi connected, ESP32 address %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\nWi-Fi: FAILED (check the name and password, and that the network is 2.4 GHz)");
  }
}

// ---- minimal MQTT 3.1.1 client (QoS 0), so that no library has to be installed ----
// Sends one packet (fixed header + body) with ONE write.
bool mqttSendPacket(uint8_t header, const uint8_t* body, int bodyLen) {
  uint8_t buf[160];
  int h = 0;
  buf[h++] = header;
  int len = bodyLen;
  do {
    uint8_t b = len % 128;
    len /= 128;
    if (len > 0) b |= 0x80;
    buf[h++] = b;
  } while (len > 0);
  if (h + bodyLen > (int)sizeof(buf)) return false;
  if (bodyLen > 0) memcpy(buf + h, body, bodyLen);
  return wifiClient.write(buf, h + bodyLen) == (size_t)(h + bodyLen);
}

bool mqttConnect() {
  wifiClient.stop();
  if (!wifiClient.connect(MQTT_HOST, MQTT_PORT)) return false;
  wifiClient.setNoDelay(true);
  const char* cid = "aiot10-machine4-esp32";
  int cidLen = strlen(cid);
  uint8_t body[64];
  int n = 0;
  body[n++] = 0x00; body[n++] = 0x04;                       // protocol name "MQTT"
  body[n++] = 'M';  body[n++] = 'Q'; body[n++] = 'T'; body[n++] = 'T';
  body[n++] = 0x04;                                         // protocol level 3.1.1
  body[n++] = 0x02;                                         // clean session
  body[n++] = 0x00; body[n++] = 60;                         // keep-alive 60 s (we publish every 2 s)
  body[n++] = (cidLen >> 8) & 0xFF; body[n++] = cidLen & 0xFF;
  memcpy(body + n, cid, cidLen);
  n += cidLen;
  if (!mqttSendPacket(0x10, body, n)) return false;
  unsigned long t0 = millis();
  while (wifiClient.available() < 4 && millis() - t0 < 3000) {
    delay(10);
    kick();
  }
  if (wifiClient.available() < 4) return false;
  uint8_t ack[4];
  for (int i = 0; i < 4; i++) ack[i] = wifiClient.read();
  return ack[0] == 0x20 && ack[3] == 0x00;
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

// Adds one MQTT PUBLISH message (QoS 0) to the send buffer. Nothing is sent yet.
// The topic and payload buffers are small, so the message is always shorter than 128 bytes:
// its length fits in one byte.
void queueValue(const char* sensor, float v) {
  if (isnan(v)) return;
  char topic[64];
  char payload[48];
  snprintf(topic, sizeof(topic), "%s/%s/%s", MQTT_ROOT, MACHINE_ID, sensor);
  snprintf(payload, sizeof(payload), "{\"t\":%lu,\"value\":%.4f}", millis() / 1000UL, v);
  int tl = strlen(topic);
  int pl = strlen(payload);
  int remaining = 2 + tl + pl;
  if (sendLen + 2 + remaining > (int)sizeof(sendBuf)) return;
  sendBuf[sendLen++] = 0x30;
  sendBuf[sendLen++] = (uint8_t)remaining;
  sendBuf[sendLen++] = (tl >> 8) & 0xFF;
  sendBuf[sendLen++] = tl & 0xFF;
  memcpy(sendBuf + sendLen, topic, tl);   sendLen += tl;
  memcpy(sendBuf + sendLen, payload, pl); sendLen += pl;
}

// Sends everything that was queued with ONE write. Returns 0 = nothing to send / not sent,
// 1 = sent, 2 = sent but slow (the connection is closed and reopened at the next cycle).
int flushValues(unsigned long &ms) {
  unsigned long t0 = millis();
  int result = 0;
  if (sendLen > 0 && mqttIsConnected()) {
    bool ok = wifiClient.write(sendBuf, sendLen) == (size_t)sendLen;
    ms = millis() - t0;
    if (ok) result = (ms > SLOW_SEND_MS) ? 2 : 1;
    if (!ok || ms > SLOW_SEND_MS) wifiClient.stop();        // fresh connection at the next cycle
  }
  sendLen = 0;
  ms = millis() - t0;
  return result;
}

// ---------------- setup / loop ----------------
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println();
  Serial.println("AIoT-10 Machine 4 (Wi-Fi + MQTT) v5");

  esp_reset_reason_t why = esp_reset_reason();
  Serial.printf("Reset reason: %s\n", resetName(why));
  bool selfRestart = (why == ESP_RST_TASK_WDT || why == ESP_RST_INT_WDT || why == ESP_RST_WDT ||
                      why == ESP_RST_PANIC);
  if (selfRestart && rtcStage < ST_COUNT)
    Serial.printf(">>> The program was stuck or crashed in the stage: %s\n", STAGE_NAME[rtcStage]);
  rtcStage = ST_START;

  analogReadResolution(12);
  analogSetPinAttenuation(PIN_CUR, ADC_11db);
  analogSetPinAttenuation(PIN_VOLT, ADC_11db);

  dht.begin();
  if (mpuInit()) Serial.println("MPU6050: found");
  else           Serial.println("MPU6050: NOT FOUND (check SDA = D21, SCL = D22, VCC = 3V3, GND)");

  ensureWifi();
  ensureMqtt();

  if (selfRestart && rtcMagic == ZERO_MAGIC) {
    // the motor may be running now: keep the zero level measured at the last normal start
    zeroCurrentMv = rtcZeroMv;
    Serial.printf("ACS712 zero level kept from before the restart: %.0f mV\n", zeroCurrentMv);
    Serial.println("READY (restarted by itself).");
  } else {
    // zero level of the current sensor, measured AFTER the Wi-Fi is on (the radio shifts the analog readings)
    delay(1000);
    float pinMv = readPinMv(PIN_CUR, 3000);
    zeroCurrentMv = pinMv / DIV_RATIO_CUR;
    rtcZeroMv = zeroCurrentMv;
    rtcMagic = ZERO_MAGIC;
    Serial.printf("ACS712 zero level: %.0f mV\n", zeroCurrentMv);
    Serial.println("READY. You can plug the 12 V adapter now.");
  }
  Serial.println("temp_C  hum_%  current_A  voltage_V  vib_low   vib_mid   vib_high  vib_rms   vib_peak  sent  net_ms");
  startWatchdog();
}

void loop() {
  setStage(ST_WIFI);
  ensureWifi();
  setStage(ST_MQTT);
  ensureMqtt();
  while (wifiClient.available()) wifiClient.read();         // discard anything the broker sends

  setStage(ST_SENSORS);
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

  setStage(ST_VIBRATION);
  VibFeatures vf;
  bool vibOk = vibrationFeatures(vf);

  // vibration_rms is queued LAST: the recorder and the platform use it as the end-of-cycle signal
  setStage(ST_SEND);
  queueValue("temperature", lastTemp);
  queueValue("humidity", lastHum);
  queueValue("tension", voltage_V);
  queueValue("current", current_A);
  if (vibOk) {
    queueValue("vibration_peak", vf.peak);
    queueValue("vibration_low", vf.low);
    queueValue("vibration_mid", vf.mid);
    queueValue("vibration_high", vf.high);
    queueValue("vibration_rms", vf.rms);
  }
  unsigned long netMs = 0;
  int sent = flushValues(netMs);

  Serial.printf("%6.1f  %5.1f  %9.3f  %9.2f  %8.4f  %8.4f  %8.4f  %8.4f  %8.4f  %-4s  %lu\n",
                lastTemp, lastHum, current_A, voltage_V,
                vibOk ? vf.low : NAN, vibOk ? vf.mid : NAN, vibOk ? vf.high : NAN,
                vibOk ? vf.rms : NAN, vibOk ? vf.peak : NAN,
                sent == 1 ? "yes" : (sent == 2 ? "slow" : "NO"), netMs);
  delay(50);
}
