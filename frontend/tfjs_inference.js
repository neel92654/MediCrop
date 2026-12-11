/**
 * MediCrop Browser-Side TensorFlow.js Inference Engine
 * Runs ResNet50 plant disease classification locally in the user's browser.
 */
(function () {
    let cachedModel = null;
    let cachedClassNames = null;

    function estimateSeverity(confidence) {
        if (confidence >= 0.8) return 'Mild/Minor';
        if (confidence >= 0.5) return 'Moderate';
        return 'Severe/Uncertain';
    }

    function getFallbackRecommendations(diseaseName, isHealthy) {
        if (isHealthy) {
            return [
                {
                    title: 'Maintain Routine Care',
                    description: 'Continue regular watering, balanced fertilization, and sunlight exposure.',
                    icon: 'agriculture'
                },
                {
                    title: 'Preventive Monitoring',
                    description: 'Inspect leaves weekly for early signs of spots, curling, or pests.',
                    icon: 'visibility'
                },
                {
                    title: 'Good Air Circulation',
                    description: 'Keep foliage dry and avoid overcrowding to prevent fungal growth.',
                    icon: 'air'
                }
            ];
        }

        return [
            {
                title: 'Isolate & Prune',
                description: `Remove severely affected leaves showing ${diseaseName} symptoms to slow spread.`,
                icon: 'content_cut'
            },
            {
                title: 'Targeted Treatment',
                description: 'Apply an appropriate crop-safe fungicide or bactericide per label instructions.',
                icon: 'medication_liquid'
            },
            {
                title: 'Adjust Watering',
                description: 'Water at the soil base in the morning and avoid wetting foliage.',
                icon: 'water_drop'
            },
            {
                title: 'Consult Local Expert',
                description: 'Verify diagnosis with your local agricultural extension service if symptoms persist.',
                icon: 'groups'
            }
        ];
    }

    async function ensureModelAndClasses(onProgress) {
        const cfg = window.MEDICROP_CONFIG || {};
        const modelUrl = cfg.TFJS_MODEL_URL || 'tfjs_model/model.json';
        const classesUrl = cfg.CLASS_INDICES_URL || 'class_indices.json';

        if (!cachedClassNames) {
            const resp = await fetch(classesUrl);
            if (!resp.ok) {
                throw new Error(`Failed to load class indices (${resp.status})`);
            }
            const mapping = await resp.json();
            cachedClassNames = Object.entries(mapping)
                .sort((a, b) => a[1] - b[1])
                .map(([name]) => name);
        }

        if (!cachedModel) {
            if (typeof tf === 'undefined') {
                throw new Error('TensorFlow.js failed to load. Please check your internet connection.');
            }
            cachedModel = await tf.loadLayersModel(modelUrl, {
                onProgress: (fraction) => {
                    if (typeof onProgress === 'function') {
                        onProgress(fraction);
                    }
                }
            });
        }

        return { model: cachedModel, classNames: cachedClassNames };
    }

    function loadImageElement(dataUrl) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.crossOrigin = 'anonymous';
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error('Failed to decode uploaded image'));
            img.src = dataUrl;
        });
    }

    async function predictImageInBrowser(imageDataUrl, onStatus) {
        const updateStatus = (msg) => {
            if (typeof onStatus === 'function') onStatus(msg);
        };

        updateStatus('Loading TensorFlow.js model...');
        const { model, classNames } = await ensureModelAndClasses((fraction) => {
            const pct = Math.min(100, Math.round(fraction * 100));
            updateStatus(`Downloading AI model (${pct}%)...`);
        });

        updateStatus('Preprocessing image (224×224 RGB)...');
        const img = await loadImageElement(imageDataUrl);

        let inputTensor = null;
        let outputTensor = null;
        let probs = null;

        try {
            inputTensor = tf.tidy(() => {
                const pixels = tf.browser.fromPixels(img, 3);
                const resized = tf.image.resizeBilinear(pixels, [224, 224]);
                return resized.toFloat().div(255.0).expandDims(0);
            });

            updateStatus('Running neural network in browser...');
            outputTensor = model.predict(inputTensor);
            probs = Array.from(await outputTensor.data());
        } finally {
            if (inputTensor) inputTensor.dispose();
            if (outputTensor) outputTensor.dispose();
        }

        if (!probs || probs.length !== classNames.length) {
            throw new Error(`Model output size (${probs ? probs.length : 0}) does not match classes (${classNames.length})`);
        }

        const indexed = probs.map((prob, idx) => ({
            class: classNames[idx],
            confidence: prob,
            confidence_percent: `${(prob * 100).toFixed(2)}%`
        }));
        indexed.sort((a, b) => b.confidence - a.confidence);

        const top = indexed[0];
        const topClass = top.class;
        const severity = estimateSeverity(top.confidence);
        const category = topClass.includes('pest_') ? 'pest' : 'plant_disease';
        const displayClass = topClass.replace('pest_', '').replace(/_/g, ' ');
        const isHealthy = topClass.toLowerCase().includes('healthy');
        const parts = topClass.split('___');
        const diseaseName = parts[1] ? parts[1].replace(/_/g, ' ') : displayClass;

        return {
            success: true,
            prediction: {
                class: displayClass,
                raw_class: topClass,
                category,
                confidence: top.confidence,
                confidence_percent: top.confidence_percent,
                severity
            },
            top_5_predictions: indexed.slice(0, 5),
            recommendations: getFallbackRecommendations(diseaseName, isHealthy),
            timestamp: new Date().toISOString()
        };
    }

    window.MediCropTFJS = {
        predictImageInBrowser,
        ensureModelAndClasses
    };
})();
