# Vindhya V200 Controller Support FAQ

Fictional document written for evaluation. Company: Aravalli Components.

## Warranty

The Vindhya V200 controller has a 36 month warranty from the date of purchase. Water damage and unauthorised firmware void the warranty. The sensor pack sold with the controller is covered for only 12 months.

## Operating Limits

The controller works between minus 10 and 55 degrees Celsius. It accepts a supply voltage of 9 to 30 volts DC and draws at most 14 watts. The enclosure is rated IP65.

## Firmware

Firmware 4.2 added encrypted telemetry over MQTT. Devices on firmware older than 3.8 must first be upgraded to 3.8 before moving to 4.2. A firmware upgrade takes about 6 minutes and the device must not lose power during that time.

## Error Codes

Error E17 means the sensor pack is disconnected. Error E23 means the internal temperature exceeded the operating limit, and the controller shuts down until it cools below 45 degrees Celsius. Error E31 means the telemetry certificate has expired.

## Returns

Defective units can be returned within 45 days for a full refund. After 45 days, defective units under warranty are repaired or replaced, and the turnaround is 10 business days.
