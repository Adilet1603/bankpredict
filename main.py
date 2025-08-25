import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

credit_app = FastAPI()

model = joblib.load('model.pkl')
scaler = joblib.load('scaler.pkl')

in_home = ['OTHER', 'OWN', 'RENT']

class PersonSchema(BaseModel):
    person_age: int
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: int
    loan_int_rate: float
    credit_score: int
    loan_percent_income: int


@credit_app.post('/predict')
async def predict(person: PersonSchema):
    person_dict = dict(person)

    new_home = person_dict.pop('person_home_ownership')
    home1_0 = [1 if new_home == i else 0 for i in in_home]

    features=list(person_dict.values()) + home1_0

    scaled = scaler.transform([features])


    prediction = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0][1]


    return {'loan status': int(prediction), 'percent': f'{round(proba)*100}%'}

if __name__== '__main__':
    uvicorn.run(credit_app, host='127.0.0.1', port=8000)