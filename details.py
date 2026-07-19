import face_recognition
import cv2
import numpy as np

# --- 1. Load Known Faces and Encodings ---
# Create arrays of known face encodings and their names
known_face_encodings = []
known_face_names = []

# Example: Load a known face (replace with your own images)
# Ensure 'your_known_person.jpg' is in the same directory or provide the full path
try:
    person_image = face_recognition.load_image_file("NABOJEET BISWAS.jpg")
    person_face_encoding = face_recognition.face_encodings(person_image)[0]
    known_face_encodings.append(person_face_encoding)
    known_face_names.append("NABOJEET BISWAS") # Replace with the actual name
except FileNotFoundError:
    print("Error: 'NABOJEET BISWAS.jpg' not found. Please provide a known face image.")
    exit()

# Add more known faces as needed
# Example:
# another_person_image = face_recognition.load_image_file("another_person.jpg")
# another_person_encoding = face_recognition.face_encodings(another_person_image)[0]
# known_face_encodings.append(another_person_encoding)
# known_face_names.append("Another Person")

# --- 2. Process an Unknown Image (or video stream) ---
# Load an image to test (replace with your own image or webcam feed)
try:
    unknown_image = face_recognition.load_image_file("NABOJEET BISWAS.jpg")
except FileNotFoundError:
    print("Error: 'NABOJEET BISWAS.jpg' not found. Please provide an image to test.")
    exit()

# Find all the faces and face encodings in the unknown image
face_locations = face_recognition.face_locations(unknown_image)
face_encodings = face_recognition.face_encodings(unknown_image, face_locations)

# Convert the image to BGR (OpenCV format) for display
rgb_image = cv2.cvtColor(unknown_image, cv2.COLOR_RGB2BGR)

# Loop through each face found in the unknown image
for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
    # Compare the unknown face with known faces
    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)

    name = "Unknown"

    # If a match is found in known_face_encodings, find the best match
    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
    best_match_index = np.argmin(face_distances)
    if matches[best_match_index]:
        name = known_face_names[best_match_index]

    # Draw a box around the face
    cv2.rectangle(rgb_image, (left, top), (right, bottom), (0, 255, 0), 2)

    # Draw a label with the name below the face
    cv2.rectangle(rgb_image, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(rgb_image, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

# Display the resulting image
cv2.imshow('Face Recognition', rgb_image)
cv2.waitKey(0)
cv2.destroyAllWindows()