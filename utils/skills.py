KNOWN_SKILLS = {

"python",

"java",

"aws",

"docker",

"kubernetes",

"sql",

"linux",

"react",

"javascript",

"machine learning",

"tensorflow",

"pytorch",

"git"

}

def extract_skills(text):

    text = text.lower()

    return {
        skill
        for skill in KNOWN_SKILLS
        if skill in text
    }