# Digit Recognition Web App 🤖

A beautiful web application for handwritten digit recognition using your trained MNIST model with two input methods:

## Features ✨

1. **Mouse Drawing**: Draw digits directly on the canvas with your mouse or touch
2. **Camera Input**: Capture handwritten digits using your device's camera
3. **Real-time Predictions**: Get instant predictions with confidence scores
4. **Probability Distribution**: See confidence levels for all digits (0-9)
5. **Responsive Design**: Works on desktop and mobile devices

## Setup & Installation 🚀

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Model is Available**:
   Make sure you have `mnist_ann_model.h5` in the same directory (run `main.py` first if needed)

3. **Run the Web App**:
   ```bash
   python app.py
   ```

4. **Open in Browser**:
   Navigate to `http://localhost:5000`

## Usage Instructions 📖

### Mouse Drawing Method
1. Click "Draw with Mouse" section
2. Draw a digit (0-9) on the white canvas
3. Click "Predict" to get AI prediction
4. Click "Clear" to start over

### Camera Method  
1. Click "Start Camera" to access your device camera
2. Point camera at a handwritten digit on paper
3. Click "Capture" to take a photo
4. Click "Predict" to get AI prediction
5. Click "Stop" when finished

## Features & UI Elements 🎨

- **Gradient Backgrounds**: Beautiful purple gradient design
- **Interactive Canvas**: Smooth drawing with touch support
- **Live Camera Feed**: Real-time camera preview
- **Confidence Meter**: Visual progress bar showing prediction confidence
- **Probability Grid**: Shows confidence for all digits 0-9
- **Responsive Layout**: Adapts to different screen sizes
- **Error Handling**: User-friendly error messages

## Technical Details 🔧

- **Backend**: Flask web framework
- **Frontend**: HTML5, CSS3, JavaScript
- **ML Model**: TensorFlow/Keras MNIST model
- **Image Processing**: OpenCV, PIL for preprocessing
- **Camera**: WebRTC getUserMedia API

## File Structure 📁

```
digit_recognise/
├── app.py              # Flask backend server
├── main.py             # Model training script  
├── mnist_ann_model.h5  # Trained model file
├── requirements.txt    # Python dependencies
└── templates/
    └── index.html      # Web interface
```

## Troubleshooting 🛠️

**Camera not working?**
- Ensure HTTPS (for production) or localhost
- Grant camera permissions in browser
- Try different browsers (Chrome/Firefox recommended)

**Model not loading?**
- Run `python main.py` first to train and save model
- Check if `mnist_ann_model.h5` exists in directory

**Drawing not responsive?**
- Try using a different browser
- Clear browser cache
- Check JavaScript console for errors

## Performance Tips 💡

- Use good lighting for camera input
- Draw digits clearly with thick lines
- Center digits in camera view
- Use contrasting background (dark digit on light paper)

---

🎉 **Enjoy exploring AI digit recognition!** 

The model achieves ~98% accuracy on test data and provides real-time predictions through an intuitive web interface.