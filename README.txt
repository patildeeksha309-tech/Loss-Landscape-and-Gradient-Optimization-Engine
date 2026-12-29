LOSS LANDSCAPE & GRADIENT OPTIMIZATION ENGINE — UPDATED PHOTO EDITION

HOW TO RUN
1. Extract the entire ZIP.
2. Double-click index.html in the extracted folder.
3. Training runs automatically in a modern Chrome, Edge or Firefox browser.
No Python, terminal, server, API key or internet connection is required.

FEATURES
- 16 distinct, realistic AI-generated reference images of tomato, potato, rice and maize
  (healthy and diseased examples, approximately 309 x 309 pixels)
- CNN optimizer comparison: SGD, Momentum, RMSprop and Adam
- Training/validation loss and gradient norms, test accuracy, 3D loss landscape
- Held-out reference image prediction and local photo upload (JPG, PNG, WebP)
- CSV download, more photos, configurable epochs and rotatable landscape

HOW IT WORKS
The 16 AI-generated source images are bundled in crop-data.js, along with their 16x16
RGB model inputs. The engine creates 400 augmented variants using brightness,
contrast, small color noise, flipping and rotation. Original source images are split
first: eight train, four validation and four test sources. No source appears in
multiple splits. There are 280 train, 60 validation and 60 test variants.
The CNN uses trainable convolutional filters, ReLU, global average pooling and a
sigmoid classifier. All optimizers start from identical weights and see identical
batch orders. The best model is selected by final validation loss. The plotted
landscape is the actual validation loss on a 19x19 two-direction parameter slice.
Reference prediction uses unaugmented held-out examples. Uploaded photos are
center-cropped and resized to 16x16, processed locally, and assigned an experimental
binary model score. The uploaded image is not transmitted or stored.

LIMITATIONS
The reference images are AI-generated and not real drone photographs. Source-level
sample size is small. Augmented variants do not represent independent real plants.
This is an academic optimizer demonstration only, not a validated plant disease
diagnosis system. Classifier scores and measured accuracy on these synthetic
examples cannot be generalized to real photos.
