import 'dart:async';
import 'dart:io';
import 'dart:math'; // Import dart:math for rounding
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
import 'package:sensors_plus/sensors_plus.dart';
import 'package:csv/csv.dart';
import 'package:geolocator/geolocator.dart'; // Import geolocator

void main() {
  runApp(MyApp());
}

// Entry point
class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Sensor Data App',
      theme: ThemeData(
        primarySwatch: Colors.blue,
      ),
      home: SensorDataPage(),
    );
  }
}

class SensorDataPage extends StatefulWidget {
  @override
  _SensorDataPageState createState() => _SensorDataPageState();
}

class _SensorDataPageState extends State<SensorDataPage> {
  String _accelerometerData = "Accelerometer Data: \nX: 0.0\nY: 0.0\nZ: 0.0";
  String _gyroscopeData = "Gyroscope Data: \nX: 0.0\nY: 0.0\nZ: 0.0";
  String _gpsData = "GPS Data: \nLat: 0.0\nLon: 0.0"; // Add GPS data

  bool _isListening = false;

  // Subscriptions to sensor events
  StreamSubscription<AccelerometerEvent>? _accelerometerSubscription;
  StreamSubscription<GyroscopeEvent>? _gyroscopeSubscription;
  StreamSubscription<Position>? _gpsSubscription; // GPS subscription

  // CSV file path
  late String csvFilePath;

  // List to hold CSV data
  List<List<dynamic>> csvData = [];

  // Moving average variables for Z-axis of accelerometer
  final int zWindowSize = 10; // Window size for the moving average
  List<double> zValues = []; // List to store recent Z-values for smoothing

  // Variables to store rounded values for the current sensor readings
  double accX = 0.0, accY = 0.0, accZ = 0.0;
  double gyroX = 0.0, gyroY = 0.0, gyroZ = 0.0;
  double lat = 0.0, lon = 0.0;

  @override
  void initState() {
    super.initState();
  }

  // Function to round to 2 decimal places
  double roundToTwoDecimals(double value) {
    return (value * 100).round() / 100;
  }

  // Calculate the moving average of the Z-axis accelerometer data
  double _getLinearZ(double newValue) {
    // Add the new Z-value to the list
    zValues.add(newValue);

    // Keep only the latest zWindowSize values
    if (zValues.length > zWindowSize) {
      zValues.removeAt(0);
    }

    // Return the average of the values in the window
    double sum = zValues.reduce((a, b) => a + b);
    return sum / zValues.length;
  }

  void _startListening() async {
    setState(() {
      _isListening = true;
    });

    // Initialize new row for this session
    csvData = [];

    // Get the Downloads directory path
    Directory downloadsDirectory = await getDownloadsDirectory();
    csvFilePath = '${downloadsDirectory.path}/sensor_data.csv';

    // Request GPS permission
    await _requestLocationPermission();

    // Listen to accelerometer updates
    _accelerometerSubscription = accelerometerEvents.listen((AccelerometerEvent event) {
      // Apply moving average to the Z-axis value and round to 2 decimal places
      double linearZ = roundToTwoDecimals(_getLinearZ(event.z));

      // Round accelerometer data to two decimal places
      accX = roundToTwoDecimals(event.x);
      accY = roundToTwoDecimals(event.y);
      accZ = linearZ;

      setState(() {
        _accelerometerData = "Accelerometer Data: \nX: $accX\nY: $accY\nZ: $accZ";
        _addRowToCsv(); // Add the row after updating accelerometer data
      });
    });

    // Listen to gyroscope updates
    _gyroscopeSubscription = gyroscopeEvents.listen((GyroscopeEvent event) {
      // Round gyroscope data to two decimal places
      gyroX = roundToTwoDecimals(event.x);
      gyroY = roundToTwoDecimals(event.y);
      gyroZ = roundToTwoDecimals(event.z);

      setState(() {
        _gyroscopeData = "Gyroscope Data: \nX: $gyroX\nY: $gyroY\nZ: $gyroZ";
        _addRowToCsv(); // Add the row after updating gyroscope data
      });
    });

    // Listen to GPS updates
    _gpsSubscription = Geolocator.getPositionStream().listen((Position position) {
      lat = roundToTwoDecimals(position.latitude);
      lon = roundToTwoDecimals(position.longitude);

      setState(() {
        _gpsData = "GPS Data: \nLat: $lat\nLon: $lon";
        _addRowToCsv(); // Add the row after updating GPS data
      });
    });
  }

  Future<void> _requestLocationPermission() async {
    LocationPermission permission = await Geolocator.checkPermission();
    
    if (permission == LocationPermission.denied || permission == LocationPermission.deniedForever) {
      permission = await Geolocator.requestPermission();
      
      if (permission != LocationPermission.whileInUse && permission != LocationPermission.always) {
        throw Exception("Location permission is required.");
      }
    }
    
    // Check if location services are enabled
    bool serviceEnabled = await Geolocator.isLocationServiceEnabled();
    if (!serviceEnabled) {
      throw Exception("Location services must be enabled.");
    }
  }

  void _addRowToCsv() {
    if (_isListening) {
      // Add the current sensor readings as a new row
      csvData.add([gyroX, gyroY, gyroZ, accX, accY, accZ, lat, lon]);
    }
  }

  void _stopListening() {
    setState(() {
      _isListening = false;
      _accelerometerData = "Accelerometer Data: \nX: 0.0\nY: 0.0\nZ: 0.0"; // Reset display
      _gyroscopeData = "Gyroscope Data: \nX: 0.0\nY: 0.0\nZ: 0.0"; // Reset display
      _gpsData = "GPS Data: \nLat: 0.0\nLon: 0.0"; // Reset GPS data
    });

    // Cancel subscriptions to stop listening to sensor and GPS updates
    _accelerometerSubscription?.cancel();
    _gyroscopeSubscription?.cancel();
    _gpsSubscription?.cancel();

    // Save the data to CSV
    _saveToCSV();
  }

  Future<void> _saveToCSV() async {
    String csv = const ListToCsvConverter().convert(csvData);
    final file = File(csvFilePath);
    await file.writeAsString(csv);
    print('Data saved to $csvFilePath');
  }

  Future<Directory> getDownloadsDirectory() async {
    if (Platform.isAndroid) {
      return Directory('/storage/emulated/0/Download');
    } else if (Platform.isIOS) {
      return await getApplicationDocumentsDirectory();
    }
    throw Exception('Unsupported platform');
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Sensor Data App'),
      ),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            // Display accelerometer data
            Text(
              _accelerometerData,
              style: TextStyle(fontSize: 20),
              textAlign: TextAlign.center,
            ),
            SizedBox(height: 20),
            // Display gyroscope data
            Text(
              _gyroscopeData,
              style: TextStyle(fontSize: 20),
              textAlign: TextAlign.center,
            ),
            SizedBox(height: 20),
            // Display GPS data
            Text(
              _gpsData,
              style: TextStyle(fontSize: 20),
              textAlign: TextAlign.center,
            ),
            SizedBox(height: 40),
            // Start button
            ElevatedButton(
              onPressed: _isListening ? null : _startListening, // Disable if already listening
              child: Text('Start Data'),
            ),
            SizedBox(height: 20),
            // Stop button
            ElevatedButton(
              onPressed: _isListening ? _stopListening : null, // Disable if not listening
              child: Text('Stop Data'),
            ),
          ],
        ),
      ),
    );
  }

  @override
  void dispose() {
    _accelerometerSubscription?.cancel();
    _gyroscopeSubscription?.cancel();
    _gpsSubscription?.cancel(); // Dispose of GPS subscription
    super.dispose();
  }
}
