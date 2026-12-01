
# Read text from a file
with open("input.txt", "r") as file:
    text = file.read().lower().split()

# Count and print word occurrences
for w in set(text):
    print(w, ":", text.count(w))