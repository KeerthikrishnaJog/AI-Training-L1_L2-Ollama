# //give me a code for the following system 
# '''Authentication service-
# Implement a user login system in python that accepts username and password input and validates credentials against a mock database(may be .json file).
# [ 
# 	{ "username": "tom", "password": "tom123"},
# 	{ "username": "jerry", "password": "jerry123"}
# ]'''
# Here's a simple implementation of a user login system in Python that validates credentials against a mock database stored in a JSON file.

import json
from pdb import main

def load_users():
    with open("users.json", "r") as f:
        return json.load(f)

def validate_login(username, password):
    users = load_users()
    for user in users:
        if user["username"] == username and user["password"] == password:
            return True
    return False

def main():
    username = input("Enter username: ")
    password = input("Enter password: ")
    if validate_login(username, password):
        print("Login successful!")
    else:
        print("Invalid credentials.")
        
if __name__ == "__main__":
	main()