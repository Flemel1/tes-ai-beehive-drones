import pymongo
from datetime import datetime

myclient = pymongo.MongoClient("mongodb://localhost:27017/")
mydb = myclient["palm_ripeness_detection"]
mycol = mydb["counter"]

class SaveCounting:
    def __init__(self, name, amount):
        self.name = name
        self.amount = amount
        self.today = datetime.today()

        obj = { "name": self.name, "amount": self.amount, "created_at": self.today }
        print(obj)

        x = mycol.insert_one(obj)

