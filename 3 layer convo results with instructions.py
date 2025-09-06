def generate_sample_feature_maps():
    # Replace this with code to load your actual feature maps
    # They should be in the format: [conv1_real, conv2_real, conv3_real], [conv1_fake, conv2_fake, conv3_fake]
    # Each element should be a numpy array of shape (batch_size, channels, height, width)
    
    # Example for loading your data:
    # real_features = [
    #     np.load('conv1_real_features.npy'),
    #     np.load('conv2_real_features.npy'),
    #     np.load('conv3_real_features.npy')
    # ]
    # fake_features = [
    #     np.load('conv1_fake_features.npy'),
    #     np.load('conv2_fake_features.npy'),
    #     np.load('conv3_fake_features.npy')
    # ]
    
    # For now, we'll use the sample data
    real_features = []
    fake_features = []
    
    for layer in range(3):
        channels = 64 if layer == 0 else 128 if layer == 1 else 256
        real = np.random.randn(1, channels, 32, 32)
        fake = np.random.randn(1, channels, 32, 32) * 0.8
        real_features.append(real)
        fake_features.append(fake)
    
    return real_features, fake_features