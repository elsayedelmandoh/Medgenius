# Medgenius

**Live demo:** https://elsayedelmandoh-medgenius.hf.space

## What runs in the live demo

`app.py` is a working entry point for the project:

- **Lab test analyzer** - the rule-based analyzer from `analyzes.py`, unchanged: it compares a measured value against the reference range for that test and reports whether it falls inside it. No model involved.
- **MRI page** - classifies an uploaded brain MRI slice into glioma, meningioma, no tumour or pituitary, with probabilities. The classification uses [`Purino/mobilenetv2-brain-mri-tumor-256`](https://huggingface.co/Purino/mobilenetv2-brain-mri-tumor-256) from the Hugging Face Hub: a torchvision MobileNetV2 fine-tuned on a four-class brain MRI dataset, whose model card reports 96.4% accuracy on its own held-out split. The checkpoint ships in `model/` as ONNX, exported from the published weights for CPU inference.

A demo for this project page, not a diagnosis.

## What still needs the project's own model files

The project's own classifier and its detector are not in this repository, so that part of the pipeline cannot run here:

- `model_classification_mri.h5` - the CNN trained in `classification_mri.ipynb`. The notebook saves it, but the file was never published.
- `model_detection_mri.pth` - the Detectron2 RetinaNet behind the bounding boxes. Also not published.
- The dataset the notebook reads from (`train_dir` / `test_dir`) was local to the authors' machine.

The MRI page therefore does classification only; no bounding boxes are drawn.

## How to run locally

```bash
pip install -r requirements-space.txt
streamlit run app.py
```

Run it from the repository root so the images in `AI/mri/` resolve. `requirements-space.txt` pulls the CPU build of torch, which the MRI page needs. The original `requirements.txt` stays as the record of the full MRI app (`tensorflow==2.6.0`, `detectron2==0.5.1`, Python 3.9 and a compiled detectron2).

## AI Features
- **AI Detection Rays**: A classification ray that can determine if a condition is positive or negative, then apply detection accordingly.
- **Artificial Intelligence Chatbot**: A conversational agent for interacting with users, offering guidance on medications and medical specializations based on their symptoms.
- **Artificial Intelligence Human Model**: This feature provides insights into potential medications and medical specializations based on reported symptoms.
- **Artificial Intelligence Analysis**: A system that classifies data into positive or negative, aiding in accurate diagnosis.
- **Artificial Intelligence Speciality Detector**: Detects symptoms to identify the medical specialty best suited for the condition, allowing users to set appointments with the appropriate doctors.
- **Order a Consultation**: Identifies the nearest hospitals and pharmacies to assist in arranging medical consultations and acquiring necessary medications.

## How to Run the App
To run the application, ensure Streamlit is installed, then execute the following command in your terminal or command prompt:

```bash
streamlit run app.py
```

## Contributing
Contributions to this project are welcome! If you have ideas for new features, suggestions for improvements, or bug fixes, feel free to open issues or submit pull requests. To contribute, please follow the standard Git workflow:

1. Fork the repository.
2. Create a new branch for your feature or fix.
3. Make your changes and commit them with a descriptive message.
4. Push your branch to your forked repository.
5. Create a pull request to merge your changes.

Please ensure your code adheres to our coding standards and passes all tests before submitting a pull request.

## Author
This project is maintained by [Elsayed Elmandoh](https://www.linkedin.com/in/elsayed-elmandoh-77544428a/), an AI Engineer with interests in Machine Learning, Deep Learning, and NLP. You can connect with Elsayed on LinkedIn or follow him on [Twitter](https://twitter.com/elsayedelmandoo) for updates on AI and data science.

Happy coding!
