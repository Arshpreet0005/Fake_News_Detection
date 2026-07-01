# -*- coding: utf-8 -*-
"""
Fake news detection CLI script.
Author: Arshpreet Singh
GitHub: @Arshpreet0005
"""

import sys
import importlib
import pickle

#doc_new = ['obama is running for president in 2016']

var = input("Please enter the news text you want to verify: ")
print("You entered: " + str(var))


#function to run for prediction
def detecting_fake_news(var):    
    # support models pickled with old sklearn paths
    try:
        import sklearn.linear_model.logistic
    except ModuleNotFoundError:
        sys.modules['sklearn.linear_model.logistic'] = importlib.import_module('sklearn.linear_model._logistic')

    with open('final_model.sav', 'rb') as f:
        load_model = pickle.load(f)
    prediction = load_model.predict([var])
    prob = load_model.predict_proba([var])

    return (print("The given statement is ",prediction[0]),
        print("The truth probability score is ",prob[0][1]))


if __name__ == '__main__':
    detecting_fake_news(var)