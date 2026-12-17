
|Label|Description|
|-----|-----------|
WiFi-DSSS | DSSS-based WiFi ([802.11b](https://en.wikipedia.org/wiki/IEEE_802.11b-1999))
WiFi | OFDM-based WiFi ([802.11a/g/n/ac/ax/...](https://en.wikipedia.org/wiki/IEEE_802.11)) with 20 MHz bandwidth
WiFi-10MHz | OFDM-based WiFi with half the bandwidth/subcarrier spacing (e.g. HeidrunRQ35, Potensic Atom, Hubsan Zino 2+)
WiFi-5MHz | OFDM-based WiFi with a quarter bandwidth/subcarrier spacing (e.g. DJI mavic mini, SkyrangerR70, Skydio X10D) - not to be confused with [WiFi 802.11ah](https://en.wikipedia.org/wiki/IEEE_802.11ah) (HaLow), which uses bandwidths of 1, 2 and 4 MHz
WiFi-4MHz | OFDM-based [WiFi 802.11ah](https://en.wikipedia.org/wiki/IEEE_802.11ah) HaLow with 4 MHz bandwidth
WiFi-2MHz | OFDM-based [WiFi 802.11ah](https://en.wikipedia.org/wiki/IEEE_802.11ah) HaLow with 2 MHz bandwidth
WiFi-1MHz | OFDM-based [WiFi 802.11ah](https://en.wikipedia.org/wiki/IEEE_802.11ah) HaLow with 1 MHz bandwidth
Bluetooth | [Bluetooth BR/EDR](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-54/out/en/br-edr-controller.html) (Basic Rate/Enhanced Data), 
Bluetooth LE | [Bluetooth Low Energy](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core-54/out/en/low-energy-controller.html)
Lightbridge RC | Remote control bursts of (older) DJI drones using the Lightbridge protocol - no differentiation between Lightbridge 1.0 and 2.0
Lightbridge VL | Video link bursts of (older) DJI drones using the Lightbridge protocol - no differentiation between Lightbridge 1.0 and 2.0
OcuSync RC | Remote control bursts of DJI drones using the OcuSync protocol - no differentiation between OcuSync 1/1.5(Air)/2/3/3+/3Pro/4/4+/Enterprise versions (2,3,4)/...
OcuSync RC-C | Two coupled RC bursts (controller + goggles?) with doubled bandwidth (in DJI Avata Goggles file)
OcuSync VL | Video link bursts of DJI drones using the OcuSync protocol - no differentiation between OcuSync 1/1.5(Air)/2/3/3+/3Pro/4/4+/Enterprise versions (2,3,4)/...
DroneID | [DroneID](https://www.ndss-symposium.org/wp-content/uploads/2023/02/ndss2023_f217_paper.pdf) bursts of DJI drones, 9 OFDM symbols (first might be omitted) with ZC synchronization symbols in position 4 and 6 (see linked paper)
DroneID2 | Second version of DroneID bursts, 10 OFDM symbols with ZC synchronization symbols in position 4 - 7 
SkyLink RC | Remote control bursts of Autel drones using the SkyLink protocol - no differentiation between SkyLink 1.0 and 2.0
SkyLink VL | Video link bursts of Autel drones using the SkyLink protocol - no differentiation between SkyLink 1.0 and 2.0
ExpressLRS | [LoRa](https://de.wikipedia.org/wiki/Long_Range_Wide_Area_Network) based open-source radio control protocol (see [here](https://www.expresslrs.org/))  
Analog Video | Analog video transmission link (unaware of different standards like BTSC, PAL, SECAM, ...)
Spektrum DSMX | RC protocol from [Spektrum](https://www.spektrumrc.com/spm-bs-dsmx.html) using FHSS and DSSS
Spektrum DSMX ? | TBD if Spektrum DSMX is correct (NineEagles data in open source dataset of Basak et al.)
SJRC RC | RC link of the SJRC F11 Pro
Yuneec RC | RC link of the Yuneec Typhoon H (probably named ST16S?)
Crossfire | Remote control and telemetry link from [TBS](https://www.team-blacksheep.com/products/prod:crossfire_tx)
FHSS/FSK2 | Frequency-hopping FSK2-bursts, inlcuding FrSky protocols (named ACCST/ACCESS)
FHSS/FSK2/MAVLink | Frequency-hopping FSK2-bursts which probably use the MAVLink protocol (in DEU/C-UAS_TIE_24/20240910/20240910_133656_433MHz_MAVLink_Outdoor)
FHSS/??? | Frequency-hopping RC link with unknown modulation (Q205 data in open source dataset of Basak et al.)
??? | Unknown signal bursts (in DEU/C-UAS_TIE_24/20240912/xxx_RFDesign-RFD-900-868+_xxx)