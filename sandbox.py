#!/usr/bin/env python
# coding: utf-8

# In[151]:


import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn import tree


# In[152]:


data = pd.read_csv("./Dataset/spam.csv")
data = data.drop(columns=['Unnamed: 0'])

data.head(5)

# In[153]:


X_raw = data['Sample']
y = data['Result']
y = y.replace("ham",0).replace('spam',1).astype(int)
y


# In[154]:


X_raw = X_raw.str.lower()

# In[155]:


X_train, X_test, y_train, y_test = train_test_split(X_raw,y,test_size=0.2)


# In[156]:


vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(X_train)



# In[157]:


model = DecisionTreeClassifier()
model.fit(X_train_vectorized,y_train)

# In[158]:


X_test_vectorized = vectorizer.transform(X_test)
prediction = model.predict(X_test_vectorized)

score = accuracy_score(y_test,prediction)
score

# In[ ]:


msg =[ "CONGRATULATIONS! You have been selected as the winner of a brand new iPhone 16! 🎁 Click here to claim your prize immediately: http://bit.ly/fake-prize-url. Hurry, offer expires in 2 hours!","Sale Sale Sale welcome to vmart sale of the season congratulation brand new iphone16   Click here to claim your prize"]

msg = vectorizer.transform(msg)
prediction = model.predict(msg)
prediction


# In[177]:


test_cases = [
    # Normal messages (Ham)
    {"text": "Hey, are we still meeting at 5 PM?", "label": 0},
    {"text": "Can you send me the report by tomorrow?", "label": 0},
    {"text": "Happy Birthday! Have a wonderful day!", "label": 0},
    {"text": "Don't forget to buy milk on your way home.", "label": 0},
    {"text": "Your order has been shipped successfully.", "label": 0},

    # Classic spam
    {"text": "Congratulations! You've won $10,000. Claim now!", "label": 1},
    {"text": "FREE iPhone! Click here to claim your prize.", "label": 1},
    {"text": "Limited time offer! Buy now and save 90%.", "label": 1},
    {"text": "Earn $5000 every week working from home!", "label": 1},
    {"text": "You have been selected for a free vacation.", "label": 1},

    # Phishing
    {"text": "Your bank account is suspended. Verify immediately: http://fakebank.com", "label": 1},
    {"text": "Update your password to avoid account closure.", "label": 1},
    {"text": "Your PayPal account is locked. Login here.", "label": 1},
    {"text": "Security Alert! Confirm your identity.", "label": 1},

    # Mixed case
    {"text": "Meeting cancelled. Also, click here to win free cash.", "label": 1},
    {"text": "Hi Mom, I won a lottery today!", "label": 0},

    # URL based
    {"text": "Visit https://amazon.com to track your order.", "label": 0},
    {"text": "Click http://bit.ly/free-money to get rich.", "label": 1},

    # Discount offers
    {"text": "Get 95% OFF on all products today only!", "label": 1},
    {"text": "Your coupon code expires tomorrow.", "label": 0},

    # Urgency
    {"text": "Act now! Offer expires in 5 minutes!", "label": 1},
    {"text": "Please respond when you're free.", "label": 0},

    # Cryptocurrency scams
    {"text": "Double your Bitcoin instantly!", "label": 1},
    {"text": "Send ETH and receive double back.", "label": 1},

    # Weird capitalization
    {"text": "FrEe MoNeY ClIcK nOw!!!", "label": 1},
    {"text": "WIN WIN WIN WIN $$$$", "label": 1},

    # Emojis
    {"text": "🎉🎉 Claim your FREE gift now 🎁", "label": 1},
    {"text": "❤️ Thanks for your help today.", "label": 0},

    # Short texts
    {"text": "Hi", "label": 0},
    {"text": "Free", "label": 1},
    {"text": "Winner", "label": 1},
    {"text": "Okay", "label": 0},

    # Misspelled spam
    {"text": "Congratulashuns!! You won monney!", "label": 1},
    {"text": "Cl1ck h3re t0 cl4im pr1ze", "label": 1},

    # OTP messages
    {"text": "Your OTP is 483921. Do not share it.", "label": 0},
    {"text": "Use OTP 123456 to verify your login.", "label": 0},

    # Banking notifications
    {"text": "Rs. 1500 has been debited from your account.", "label": 0},
    {"text": "Your credit card bill is generated.", "label": 0},

    # Spam with numbers
    {"text": "Call 1800-555-555 to claim your reward.", "label": 1},
    {"text": "You have won ₹50,000 cash prize.", "label": 1},

    # Edge cases
    {"text": "", "label": 0},
    {"text": " ", "label": 0},
    {"text": "!!!!!", "label": 0},
    {"text": "1234567890", "label": 0},
]

X = [item['text'] for item in test_cases ]
y = [item['label'] for item in test_cases]

test_cases = vectorizer.transform(X)

prediction = model.predict(test_cases)
score = accuracy_score(y,prediction)
score

