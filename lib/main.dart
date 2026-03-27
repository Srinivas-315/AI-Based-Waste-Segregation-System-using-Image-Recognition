import 'dart:io';
import 'dart:math';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart' as tfl;
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart' show rootBundle;

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const TrashSegApp());
}

class TrashSegApp extends StatelessWidget {
  const TrashSegApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Trash Segregation',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.green),
        useMaterial3: true,
      ),
      home: const TrashHomePage(),
      debugShowCheckedModeBanner: false,
    );
  }
}

class TrashHomePage extends StatefulWidget {
  const TrashHomePage({super.key});

  @override
  State<TrashHomePage> createState() => _TrashHomePageState();
}

class _TrashHomePageState extends State<TrashHomePage> {
  final ImagePicker _picker = ImagePicker();

  tfl.Interpreter? _interpreter;
  List<String> _labels = [];
  bool _modelLoaded = false;

  File? _image;
  bool _isLoading = false;
  List<Map<String, dynamic>> _predictions = [];

  late int _inputHeight;
  late int _inputWidth;
  late int _inputChannels;
  bool _inputIsFloat = true;

  @override
  void initState() {
    super.initState();
    _loadModelAndLabels();
  }

  Future<void> _loadModelAndLabels() async {
    try {
      // Load model from assets
      final interpreter = await tfl.Interpreter.fromAsset(
        'assets/model/trash_model.tflite',
      );

      // Input tensor info
      final inputTensor = interpreter.getInputTensor(0);
      final inputShape = inputTensor.shape; // e.g. [1, 224, 224, 3]
      final inputType = inputTensor.type as tfl.TensorType;

      _inputIsFloat = inputType == tfl.TensorType.float32;

      // Assume NHWC [1, H, W, C]
      _inputHeight = inputShape[inputShape.length - 3];
      _inputWidth = inputShape[inputShape.length - 2];
      _inputChannels = inputShape[inputShape.length - 1];

      // Load labels
      final labelsStr = await rootBundle.loadString('assets/model/labels.txt');
      final labels = labelsStr
          .split('\n')
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toList();

      setState(() {
        _interpreter = interpreter;
        _labels = labels;
        _modelLoaded = true;
      });

      debugPrint(
          'Model loaded. Input: $_inputWidth x $_inputHeight x $_inputChannels, float: $_inputIsFloat, labels: ${_labels.length}');
    } catch (e) {
      debugPrint('Error loading model or labels: $e');
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Failed to load model: $e')),
        );
      }
    }
  }

  Future<void> _pickImage(ImageSource source) async {
    if (!_modelLoaded) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Model not loaded yet')),
      );
      return;
    }

    final XFile? picked = await _picker.pickImage(
      source: source,
      imageQuality: 85,
    );
    if (picked == null) return;

    final file = File(picked.path);

    setState(() {
      _image = file;
      _predictions = [];
      _isLoading = true;
    });

    await _classifyImage(file);
  }

  Future<void> _classifyImage(File imageFile) async {
    if (_interpreter == null) return;

    try {
      // 1. Decode image from file
      final bytes = await imageFile.readAsBytes();
      img.Image? baseImage = img.decodeImage(bytes);
      if (baseImage == null) {
        throw Exception('Cannot decode image');
      }

      // 2. Resize to model input
      baseImage = img.copyResize(
        baseImage,
        width: _inputWidth,
        height: _inputHeight,
      );

      // 3. Build input tensor [1, H, W, C]
      dynamic input;
      if (_inputIsFloat) {
        input = List.generate(
          1,
          (_) => List.generate(
            _inputHeight,
            (y) => List.generate(
              _inputWidth,
              (x) {
                final pixel = baseImage!.getPixel(x, y);
                final rf = pixel.r / 255.0;
                final gf = pixel.g / 255.0;
                final bf = pixel.b / 255.0;

                if (_inputChannels == 3) {
                  return [rf, gf, bf];
                } else if (_inputChannels == 1) {
                  final gray = (rf + gf + bf) / 3.0;
                  return [gray];
                } else {
                  return [rf, gf, bf];
                }
              },
            ),
          ),
        );
      } else {
        // Quantized model (uint8)
        input = List.generate(
          1,
          (_) => List.generate(
            _inputHeight,
            (y) => List.generate(
              _inputWidth,
              (x) {
                final pixel = baseImage!.getPixel(x, y);
                final r = pixel.r;
                final g = pixel.g;
                final b = pixel.b;

                if (_inputChannels == 3) {
                  return [r, g, b];
                } else if (_inputChannels == 1) {
                  final gray = ((r + g + b) / 3).round();
                  return [gray];
                } else {
                  return [r, g, b];
                }
              },
            ),
          ),
        );
      }

      // 4. Prepare output buffer
      final outputTensor = _interpreter!.getOutputTensor(0);
      final outputShape = outputTensor.shape; // [1, numClasses]
      final numClasses = outputShape.last;

      // Example: [1, numClasses]
      final output = List.generate(
        outputShape[0],
        (_) => List<double>.filled(numClasses, 0.0),
      );

      // 5. Run inference
      _interpreter!.run(input, output);

      final scores =
          (output[0] as List).map((e) => (e as num).toDouble()).toList();

      final int len = min(scores.length, _labels.length);
      final List<Map<String, dynamic>> preds = [];

      for (int i = 0; i < len; i++) {
        preds.add({
          'label': _labels[i],
          'confidence': scores[i],
        });
      }

      preds.sort((a, b) =>
          (b['confidence'] as double).compareTo(a['confidence'] as double));

      setState(() {
        _isLoading = false;
        _predictions = preds;
      });
    } catch (e) {
      debugPrint('Error during inference: $e');
      if (mounted) {
        setState(() => _isLoading = false);
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Error while classifying image: $e')),
        );
      }
    }
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final topPrediction = _predictions.isNotEmpty ? _predictions.first : null;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Trash Segregation'),
        centerTitle: true,
      ),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            children: [
              if (!_modelLoaded)
                const Padding(
                  padding: EdgeInsets.only(bottom: 8.0),
                  child: Text(
                    'Loading model...',
                    style: TextStyle(fontSize: 14),
                  ),
                ),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceEvenly,
                children: [
                  ElevatedButton.icon(
                    onPressed: () => _pickImage(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Camera'),
                  ),
                  ElevatedButton.icon(
                    onPressed: () => _pickImage(ImageSource.gallery),
                    icon: const Icon(Icons.photo_library),
                    label: const Text('Gallery'),
                  ),
                ],
              ),
              const SizedBox(height: 16),
              Expanded(
                child: Center(
                  child: _image == null
                      ? const Text(
                          'Select or capture an image of trash',
                          style: TextStyle(fontSize: 16),
                        )
                      : ClipRRect(
                          borderRadius: BorderRadius.circular(16),
                          child: Image.file(
                            _image!,
                            fit: BoxFit.cover,
                            width: double.infinity,
                          ),
                        ),
                ),
              ),
              const SizedBox(height: 16),
              if (_isLoading)
                const Padding(
                  padding: EdgeInsets.all(8.0),
                  child: CircularProgressIndicator(),
                )
              else if (topPrediction != null)
                Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    const Text(
                      'Prediction:',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      topPrediction['label'].toString(),
                      style: const TextStyle(
                        fontSize: 20,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                    const SizedBox(height: 4),
                    Text(
                      'Confidence: ${(topPrediction["confidence"] * 100).toStringAsFixed(1)}%',
                    ),
                    const SizedBox(height: 12),
                    if (_predictions.length > 1)
                      const Text(
                        'Other possible classes:',
                        style: TextStyle(
                          fontSize: 14,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    for (int i = 1; i < _predictions.length; i++)
                      Text(
                        '- ${_predictions[i]["label"]} '
                        '(${(_predictions[i]["confidence"] * 100).toStringAsFixed(1)}%)',
                        style: const TextStyle(fontSize: 13),
                      ),
                  ],
                )
              else
                const Text(
                  'No prediction yet.',
                  style: TextStyle(fontSize: 14),
                ),
            ],
          ),
        ),
      ),
    );
  }
}
