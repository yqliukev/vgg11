import vgg_11

if __name__ == "__main__":
    train_data = vgg_11.load_training()
    test_data = vgg_11.load_testing()
    vgg_11.create_model(train_data, test_data)