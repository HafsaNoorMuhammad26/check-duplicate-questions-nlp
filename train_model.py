import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from features import build_features, preprocess_text

def create_synthetic_data():
    """Create synthetic training data for demo purposes"""
    print("Creating synthetic training data...")
    
    questions = [
        ("What is machine learning?", "What is ML?", 1),
        ("How to learn Python?", "Best way to learn Python programming", 1),
        ("What is artificial intelligence?", "Define AI", 1),
        ("How to cook pasta?", "What's the recipe for pasta?", 1),
        ("Best programming language?", "Which programming language is best?", 1),
        ("How to lose weight?", "Ways to reduce weight", 1),
        ("What is climate change?", "Explain global warming", 1),
        ("How to invest in stocks?", "Stock market investment tips", 1),
        ("What is data science?", "Define data science", 1),
        ("How to make coffee?", "Coffee making method", 1),
        ("What is blockchain?", "Explain blockchain technology", 1),
        ("How to meditate?", "Meditation techniques", 1),
        ("What is COVID-19?", "Coronavirus definition", 1),
        ("How to study effectively?", "Effective study methods", 1),
        ("What is cloud computing?", "Cloud technology explained", 1),
        ("How to bake a cake?", "Cake baking recipe", 1),
        ("What is deep learning?", "Deep learning definition", 1),
        ("How to write a resume?", "Resume writing tips", 1),
        ("What is quantum computing?", "Quantum computer explanation", 1),
        ("How to learn English?", "English learning methods", 1),
        ("What is cryptocurrency?", "Digital currency explanation", 1),
        ("How to start a business?", "Business startup guide", 1),
        ("What is neural network?", "Neural networks explained", 1),
        ("How to cook rice?", "Rice cooking method", 1),
        ("What is big data?", "Big data analytics", 1),
        ("How to improve memory?", "Memory enhancement techniques", 1),
        ("What is IoT?", "Internet of Things explained", 1),
        ("How to make tea?", "Tea preparation method", 1),
        ("What is 5G technology?", "5G network explanation", 1),
        ("How to exercise at home?", "Home workout routine", 1),
        ("What is virtual reality?", "VR technology explained", 1),
        ("How to save money?", "Money saving tips", 1),
        ("What is cybersecurity?", "Cyber security definition", 1),
        ("How to learn coding?", "Programming learning guide", 1),
        ("What is augmented reality?", "AR technology explained", 1),
        ("How to make pizza?", "Pizza recipe at home", 1),
        ("What is machine vision?", "Computer vision explained", 1),
        ("How to manage time?", "Time management techniques", 1),
        ("What is robotics?", "Robotics engineering", 1),
        ("How to grow plants?", "Plant growth tips", 1),
        ("What is natural language processing?", "NLP explained", 1),
        ("How to paint a room?", "Room painting guide", 1),
        ("What is computer programming?", "Coding definition", 1),
        ("How to swim?", "Swimming techniques", 1),
        ("What is software engineering?", "Software development", 1),
        ("How to cook chicken?", "Chicken recipes", 1),
        ("What is data mining?", "Data extraction techniques", 1),
        ("How to drive a car?", "Car driving lessons", 1),
        ("What is web development?", "Website creation", 1),
        ("How to make bread?", "Bread baking recipe", 1),

        ("What is machine learning?", "How to cook pizza?", 0),
        ("Python programming basics", "Best pizza recipes", 0),
        ("AI and its applications", "Weather today", 0),
        ("Data science course", "Football match results", 0),
        ("How to learn coding?", "Gardening tips for beginners", 0),
        ("What is blockchain?", "Chicken curry recipe", 0),
        ("Deep learning algorithms", "Car maintenance guide", 0),
        ("Natural language processing", "Yoga exercises", 0),
        ("Cloud computing services", "Cake decorating ideas", 0),
        ("Quantum physics", "Coffee brewing techniques", 0),
        ("Software development", "Football team rankings", 0),
        ("Machine learning models", "Hair styling methods", 0),
        ("Data analysis techniques", "Movie reviews", 0),
        ("Artificial intelligence", "Music instruments list", 0),
        ("Web development frameworks", "Travel destinations", 0),
        ("Cybersecurity threats", "Cooking oil types", 0),
        ("Big data analytics", "Pet care guide", 0),
        ("IoT devices", "Fashion trends", 0),
        ("Neural networks", "Home cleaning tips", 0),
        ("Virtual reality headsets", "Book recommendations", 0),
        ("Robotics engineering", "Dance styles", 0),
        ("5G technology", "Restaurant reviews", 0),
        ("Computer vision", "Interior design ideas", 0),
        ("Cryptocurrency trading", "Fitness equipment", 0),
        ("Data mining algorithms", "Car brands comparison", 0),
        ("Augmented reality apps", "Weather forecasting", 0),
        ("Quantum computing", "Cooking recipes", 0),
        ("Network security", "Gardening tools", 0),
        ("Database management", "Musical instruments", 0),
        ("Operating systems", "Travel packing tips", 0),
        ("Programming languages", "Movie genres", 0),
        ("Software testing", "Coffee shop locations", 0),
        ("Mobile app development", "Exercise routines", 0),
        ("Computer hardware", "Recipe ingredients", 0),
        ("Data structures", "Fashion accessories", 0),
        ("Algorithms", "Home decor ideas", 0),
        ("Web design", "Vacation spots", 0),
        ("Cloud storage", "Cooking methods", 0),
        ("Machine translation", "Music bands", 0),
        ("Speech recognition", "Art techniques", 0),
        ("Predictive analytics", "Shopping malls", 0),
        ("Computer graphics", "Yoga poses", 0),
        ("Information retrieval", "Restaurant menus", 0),
        ("Recommender systems", "Car models", 0),
        ("Data visualization", "Haircut styles", 0),
        ("Text mining", "Gym exercises", 0),
        ("Pattern recognition", "Recipe books", 0),
        ("Expert systems", "Travel agencies", 0),
        ("Fuzzy logic", "Coffee beans types", 0),
        ("Genetic algorithms", "Movie theaters", 0),

        ("How to code in Java?", "Java programming tutorial", 1),
        ("Java vs Python", "Difference between Java and Python", 1),
        ("Java programming", "Making coffee with Java beans", 0),
        ("Apple iPhone features", "Apple fruit nutrition", 0),
        ("What is Amazon AWS?", "Amazon rainforest facts", 0),
        ("Python snake facts", "Python programming language", 0),
        ("How to use Git?", "Version control with Git", 1),
        ("Git commands tutorial", "Learning Git basics", 1),
        ("Git for beginners", "Cooking git fish recipe", 0),
        ("Bank account opening", "River bank erosion", 0),
        ("Cloud storage services", "Cloud formation in sky", 0),
        ("Mouse for computer", "Mouse animal facts", 0),
        ("Keyboard shortcuts", "Musical keyboard notes", 0),
        ("What is Twitter?", "Bird twittering sounds", 0),
        ("Facebook social media", "Face book for drawing", 0),
        ("Instagram photo sharing", "Instant telegram message", 0),
        ("LinkedIn professional network", "Link in chain", 0),
        ("Netflix streaming service", "Fishing net fixing", 0),
        ("Uber ride service", "Super uber vehicle", 0),
        ("Tesla electric cars", "Nikola Tesla inventor", 1),

        ("How to become rich?", "Ways to earn money", 1),
        ("Feeling sad today", "I am unhappy", 1),
        ("Happy birthday wishes", "Best birthday messages", 1),
        ("Global warming effects", "Climate change impact", 1),
        ("Healthy food choices", "Nutrition diet plan", 1),
        ("Study hard for exams", "Prepare for tests", 1),
        ("Save water daily", "Conserve water resources", 1),
        ("Learn new skills", "Acquire new abilities", 1),
        ("Time is valuable", "Time management important", 1),
        ("Exercise daily routine", "Workout regularly", 1),
        ("Read books everyday", "Daily reading habit", 1),
        ("Sleep early tonight", "Go to bed early", 1),
        ("Drink more water", "Stay hydrated always", 1),
        ("Eat fresh fruits", "Consume healthy fruits", 1),
        ("Walk for 30 minutes", "Take a walk daily", 1),
        ("Benefits of exercise", "Advantages of working out", 1),
        ("Healthy diet plan", "Nutritional meal planning", 1),
        ("Mental health awareness", "Importance of mental wellbeing", 1),
        ("Yoga for beginners", "Starting yoga practice", 1),
        ("Sleep improvement tips", "How to sleep better?", 1),
        ("Stress management techniques", "Ways to reduce stress", 1),
        ("Meditation benefits", "Advantages of meditating", 1),
        ("Drink enough water", "Stay hydrated daily", 1),

        ("Healthy heart", "Heart shape drawing", 0),
        ("Blood pressure monitor", "Monitor computer screen", 0),
        ("Vitamin C benefits", "C programming language", 0),
        ("Dental care", "Car engine care", 0),
        ("Eye exercises", "Exercise equipment", 0)
    ]
    
    augmented_data = []
    for q1, q2, label in questions:
        augmented_data.append([q1, q2, label])
        # Add some variations
        if label == 1:
            augmented_data.append([q2, q1, label])  # Reverse order
    
    df = pd.DataFrame(augmented_data, columns=['question1', 'question2', 'is_duplicate'])
    return df


df = pd.read_csv("questions.csv", nrows=50000)[["question1", "question2", "is_duplicate"]].dropna()
train, test = train_test_split(df, test_size=0.2, random_state=42)
train = pd.concat([train, create_synthetic_data()], ignore_index=True)

tfidf = TfidfVectorizer(max_features=5000)
tfidf.fit([preprocess_text(q) for q in pd.concat([train.question1, train.question2])])
X_train = build_features(train.question1, train.question2, tfidf)[0]
X_test = build_features(test.question1, test.question2, tfidf)[0]

model = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42)
model.fit(X_train, train.is_duplicate.astype(int))
print(classification_report(test.is_duplicate.astype(int), model.predict(X_test)))

joblib.dump(model, "models/duplicate_model.pkl", compress=3)
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(list(X_train.columns), "models/feature_columns.pkl")
