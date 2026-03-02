import pickle
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import accuracy_score, precision_score, make_scorer
from sklearn.model_selection import GridSearchCV, train_test_split, KFold, cross_val_score, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler


class ClassifierResult:
    """
    Cette classe permet de stocker les résultats d'un modèle
    """
    def __init__(
            self,
            matrice_confusion,
            false_positive_rate,
            true_positive_rate,
            auc,
            accuracy,
            rappel,
            precision,
            score_final_rappel,
            score_final_precision
    ):
        self.matrice_confusion = matrice_confusion
        self.false_positive_rate = false_positive_rate
        self.true_positive_rate = true_positive_rate
        self.auc = auc
        self.accuracy = accuracy
        self.rappel = rappel
        self.precision = precision
        self.score_final_rappel = score_final_rappel
        self.score_final_precision = score_final_precision

    def get_array_from_result(self):
        """
        Récupère un tableau des résultats du modèle, principalement utilisé pour la comparaison des résultats des modèles.

        :return: le tableau des résultats du modèle.
        """
        return [
            self.matrice_confusion,
            self.auc,
            self.accuracy,
            self.rappel,
            self.precision,
            self.score_final_rappel,
            self.score_final_precision
        ]


def evaluate_classifier(TY, prediction, y_score, verbose=1):
    """
    Cette fonction renvoie toutes les données permettant d'évaluer un modèle en fonction des données prédites, à savoir
      – la matrice de confusion
      – l'accuracy
      – la précision
      – le rappel
      – l'AUC
      – le score final en fonction du rappel : (accuracy + rappel) / 2
      – le score final en fonction de la précision : (accuracy + précision) / 2

    :param TY: les target des données de test
    :param prediction: les prédictions faites avec les données de test
    :param y_score: les probabilités de oui pour la classe 1
    :param verbose: Si verbose est supérieurs à 1 alors affiche dans la console les métriques et la courbe ROC
    :return: les résultats des prédictions du modèle concerné.
    """
    # Afficher la matrice de confusion
    matrice_confusion = metrics.confusion_matrix(TY, prediction)

    if verbose > 1:
        print("Matrice de confusion :\n{}".format(matrice_confusion))

    # Courbe ROC avec l'AUC
    # FPR -> False Positive Rate
    # TPR -> True Positive Rate
    # thresholds -> seuils
    fpr, tpr, thresholds = metrics.roc_curve(TY, y_score)
    auc = metrics.roc_auc_score(TY, y_score)

    # Calculer l'accuracy, le rappel ou a précision et retourner score final
    accuracy = metrics.accuracy_score(TY, prediction)
    rappel = metrics.recall_score(TY, prediction)
    precision = metrics.precision_score(TY, prediction)

    score_final_precision = (accuracy + precision) / 2
    score_final_rappel = (accuracy + rappel) / 2

    if verbose > 1:
        print("Accuracy : {}".format(accuracy))
        print("Rappel : {}".format(rappel))
        print("Precision : {}".format(precision))
        print("Score final avec précision : {}".format(score_final_precision))
        print("Score final avec rappel : {}".format(score_final_rappel))

    classifier_result = ClassifierResult(
        matrice_confusion,
        fpr,
        tpr,
        auc,
        accuracy,
        rappel,
        precision,
        score_final_rappel,
        score_final_precision
    )

    return classifier_result


def run_classifiers_train_test(dictionnaire_clfs, AX, AY, TX, TY, verbose=1):
    """
    Entraine tous les algorithmes d'apprentissage passé en paramètre avec les données d'apprentissage
    puis évalue leurs résultats avec les données de tests.

    :param dictionnaire_clfs: un dictionnaire des algorithmes d'apprentissage avec le nom du modèle en clé et l'algorithme en valeur
    :param AX: les données d'apprentissage sans les targets
    :param AY: les targets des données d'apprentissage
    :param TX: les données de test sans les targets
    :param TY: les targets des données de test
    :param verbose: le degré d'affichage dans la console.
    Si supérieur à 1 alors affiche les résultats finaux sinon affiche les résultats pour chaque algorithme
    :return: le nom du meilleur modèle avec ses résultats
    """
    classifier_result_par_nom_model = {}

    for nom_model, model in dictionnaire_clfs.items():
        model.fit(AX, AY)

        y_pred = model.predict(TX)

        # On récupère les probabilités de oui pour la classe 1
        y_score = model.predict_proba(TX)[:, 1]

        if verbose > 2:
            print("\n###################################################")
            print("Résultats pour le model : {}".format(nom_model))

        classifier_result = evaluate_classifier(TY, y_pred, y_score)

        if verbose > 2:
            print("###################################################\n")

        classifier_result_par_nom_model[nom_model] = classifier_result

    # Affichage des résultats dans un tableau
    rows = list(classifier_result_par_nom_model.keys())

    results_from_all_model = []

    for nom_model, classifier_result in classifier_result_par_nom_model.items():
        results_from_all_model.append(classifier_result.get_array_from_result())
        classifier_result.get_array_from_result()

    columns = [
        "Matrice confusion",
        "AUC",
        "Accuracy",
        "Rappel",
        "Precision",
        "Score final rappel",
        "Score final precision"
    ]

    df = pd.DataFrame(results_from_all_model, columns=columns, index=rows)

    if verbose > 1:
        print(df)

    # Affichage de la courbe ROC
    if verbose > 1:
        for nom_model, classifier_result in classifier_result_par_nom_model.items():
            plt.plot(classifier_result.false_positive_rate, classifier_result.true_positive_rate, label=nom_model)

        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend(loc="upper left")
        plt.title('Comparaison courbe ROC')
        plt.show()

    best_model, classifier_result = (
        max(classifier_result_par_nom_model.items(), key=lambda kv: kv[1].score_final_precision))

    if verbose > 1:
        print("Le meilleur modèle est : {}".format(best_model))

    return best_model, classifier_result.score_final_precision


def importance_variables(X, Y, nom_cols):
    """
    Permet de récupérer les variables qui ont le plus d'importance dans un jeu de données.
    Pour ce faire, on utilise l'algorithme Random Forest avec un nombre très important d'estimateur
    afin que ce dernier apprenne par cœur. Cela permet de faire ressortir les variables les plus importantes

    :param X: les données avec les variables
    :param Y: les targets à prédire
    :param nom_cols: le nom des colonnes
    :return: les variables triées par ordre d'importance et le random forest entraîné sur les données
    """

    clf = RandomForestClassifier(n_estimators=1000, random_state=1)
    clf.fit(X, Y)
    importances = clf.feature_importances_
    std = np.std([tree.feature_importances_ for tree in clf.estimators_], axis=0)
    sorted_idx = np.argsort(importances)[::-1]
    features = nom_cols

    features_variables = []
    for index in sorted_idx:
        features_variables.append(features[index])

    # On affiche les variables par ordre d'importances
    print(features_variables)

    padding = np.arange(X.size / len(X)) + 0.5

    plt.barh(padding, importances[sorted_idx], xerr=std[sorted_idx], align='center')
    plt.yticks(padding, features_variables)
    plt.xlabel("Relative Importance")
    plt.title("Variable Importance")
    plt.show()

    return sorted_idx, clf


def selection_nombre_optimal_variables(model, Xtrain, Ytrain, Xtest, Ytest, sorted_idx):
    """
    Sélectionne le nombre optimal de variables en fonction de leur importance.

    :param model: le modèle pour lequel on souhaite sélectionner les variables optimales
    :param Xtrain: les données d'apprentissage avec les variables
    :param Ytrain: les targets à prédire des données d'apprentissage
    :param Xtest: les données de test avec les variables
    :param Ytest: les targets à prédire des données de test
    :param sorted_idx: les ids du tableau de variable triées par ordre d'importance
    :return: le nombre optimal de variables à garder (en partant de la plus importante à la moins importante)
    """
    # Tableau de scores vide de taille = nb de features
    scores = np.zeros(Xtrain.shape[1])
    for feature in np.arange(0, Xtrain.shape[1]):
        # Sélectionne les feature + 1 premières features les plus importantes (indice 0 à feature)
        X1_f = Xtrain[:, sorted_idx[:feature + 1]]
        X2_f = Xtest[:, sorted_idx[:feature + 1]]

        model.fit(X1_f, Ytrain)
        y_model = model.predict(X2_f)

        scores[feature] = np.round(metrics.accuracy_score(Ytest, y_model), 3)

    # Affiche l'accuracy du modèle en fonction des variables rajoutées
    plt.plot(scores)
    plt.xlabel("Nombre de Variables")
    plt.ylabel("Accuracy")
    plt.title("Evolution de l'accuracy en fonction des variables")
    plt.show()

    optimal_idx = np.argmax(scores)
    nb_features_optimal = optimal_idx + 1

    return int(nb_features_optimal)


def parametrage_classifieur(x_train, y_train, estimator, params):
    """
    Recherche le meilleur paramètrage du classifieur passé en paramètre. Les classifieurs ne possédant pas les
    mêmes paramètres ces derniers doivent également être passé en paramètre.

    :param x_train: les données d'apprentissage
    :param y_train: les targets à prédire des données d'apprentissage
    :param estimator: le classifieur
    :param params: les paramètres à déterminer du classifieur
    :return: les meilleurs paramètres du modèle à utiliser
    """
    # On veut récupérer les paramètres qui maximisent le calcul (accuracy + précision) / 2
    scoring = make_scorer(accuracy_precision_mean)

    gs = GridSearchCV(
        estimator=estimator,
        param_grid=params,
        scoring=scoring,
        cv=5,
        n_jobs=-1)

    gs.fit(x_train, y_train)

    # On affiche les meilleurs paramètres du modèle pour maximiser le score final.
    print(gs.best_params_)

    return gs.best_params_


def accuracy_precision_mean(y_true, y_pred):
    """
    Retourne le calcul (accuracy + précision) / 2 utilisé pour le scoring

    :param y_true: les targets à prédire
    :param y_pred: les prédictions faitent par le modèle
    :return: le scorer
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='binary')
    return (accuracy + precision) / 2


def creer_pipeline(normalisation=True,
                   acp=False,
                   selection_variables=True,
                   k_best=10,
                   classifier_params=None):
    """
    Créée une pipeline en fonction de plusieurs paramètres

    :param normalisation: indique s'il faut normaliser les données (défaut : True)
    :param acp: indique s'il faut effecuter une ACP avec les données (défaut : False)
    :param selection_variables: indique s'il faut effectuer une sélection des variables
    :param k_best: le nombre de meilleures variables à garder
    :param classifier_params: les paramètre du classifieur
    :return: la pipeline avec les étapes
    """
    etapes = []

    if normalisation:
        etapes.append(('normalisation', StandardScaler()))

    if acp:
        etapes.append(('acp', FeatureUnion()))

    if selection_variables:
        random_forest_classifier = RandomForestClassifier(n_estimators=1000, random_state=1)

        etapes.append(('selection_variables', RFE(random_forest_classifier, n_features_to_select=k_best)))

    if classifier_params is None:
        classifier_params = {
            'hidden_layer_sizes': (40, 20),
            'random_state': 1,
            'max_iter': 500
        }

    etapes.append(('classifieur', MLPClassifier(**classifier_params)))

    pipeline = Pipeline(etapes)

    return pipeline


def sauvegarder_pipeline(pipeline, x_train, y_train, nom_fichier='pipeline_model.pkl'):
    """
    Sauvegarde la pipeline dans un pickle.

    :param pipeline: la pipeline à sauvegarder
    :param x_train: les données d'apprentissage
    :param y_train: les targets des données d'apprentissage
    :param nom_fichier: le nom du fichier (défaut : pipeline_model.pkl)
    :return: le nom du pickle dans lequel la pipeline a été sauvegardée
    """
    print("Entraînement du pipeline en cours...")
    pipeline.fit(x_train, y_train)
    print("Entraînement terminé !")

    with open(nom_fichier, 'wb') as f:
        pickle.dump(pipeline, f)

    print(f"Pipeline sauvegardé dans '{nom_fichier}'")

    return nom_fichier


def recuperer_donnees_normalisees(x_train, x_test):
    """
    Récupère les données normalisées.

    :param x_train: les données d'apprentissage
    :param x_test: les données de test
    :return:
    """
    scaler = StandardScaler()

    x_train_copy = x_train.copy()
    x_test_copy = x_test.copy()

    scaler.fit(x_train_copy)
    x_train_normalise = scaler.transform(x_train_copy)

    scaler.fit(x_test_copy)
    x_test_normalise = scaler.transform(x_test_copy)

    return x_train_normalise, x_test_normalise


def recuperer_donnees_avec_acp(nombre_variables, x_train_normalise, x_test_normalise):
    """
    Récupère les données avec les données issues de l'ACP.

    :param nombre_variables: le nombre de composantes à garder
    :param x_train_normalise: les données d'apprentissage normalisées
    :param x_test_normalise: les données de test normalisées
    :return:
    """
    acp_train = PCA(nombre_variables)

    x_train_acp = acp_train.fit_transform(x_train_normalise)[:, :3]

    acp_test = PCA(nombre_variables)
    x_test_acp = acp_test.fit_transform(x_test_normalise)[:, :3]

    x_train_concatene_pca = np.concatenate((x_train_acp, x_train_normalise), axis=1)
    x_test_concatene_pca = np.concatenate((x_test_acp, x_test_normalise), axis=1)

    return x_train_concatene_pca, x_test_concatene_pca


def pipeline_generation_train_test_split(
        dictionnaire_clfs,
        params_par_clfs,
        nom_fichier_donnees,
        nom_pickle
):
    """
    La fonction effectue plusieurs étapes pour trouver le meilleur modèle.
    Ce dernier va être enregistré dans une pipeline puis dans un pickle.
    Les étapes sont les suivantes :
      – récupère le meilleur modèle avec les données brut
      – récupère le meilleur modèle avec les données normalisées
      – récupère le meilleur modèle avec les données de l'ACP
      – déterminer le meilleur modèle en fonction du type de données (brut, normalisées, avec ACP)
      – sélectionne les variables optimales
      – recherche les meilleurs paramètres pour le modèle
      – créé une pipeline
      – l'enregistre dans un pickle

    :param dictionnaire_clfs: le dictionnaire des classifieurs avec en clé le nom du modèle et en valeur l'algorithme
    :param params_par_clfs: le dictionnaire des paramètres des classifieurs avec en clé le nom du modèle et en valeur
    les paramètres de ce dernier
    :param nom_fichier_donnees: le nom du fichier de données
    :param nom_pickle: le nom du pickle pour l'enregistrement
    :return: le nom du fichier dans lequel a été enregistré le pickle
    """

    df = pd.read_csv(nom_fichier_donnees, sep=';')

    nom_cols = df.columns.tolist()

    data_numpy = df.values

    nombre_colonne = len(df.columns)
    nombre_variables = nombre_colonne - 1

    X = data_numpy[:, :nombre_variables]
    Y = data_numpy[:, -1]

    # Séparation du jeux de données en données apprentissage et test
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=1 / 2, random_state=1)

    # Apprentissage et évaluation sur données brut
    best_modele_donnees_brut, score_donnees_brutes = run_classifiers_train_test(dictionnaire_clfs, x_train, y_train,
                                                                                x_test, y_test, verbose=2)

    # Apprentissage et évaluation sur données normalisées
    x_train_normalise, x_test_normalise = recuperer_donnees_normalisees(x_train, x_test)

    best_modele_donnees_normalisees, score_donnees_normalisees = run_classifiers_train_test(dictionnaire_clfs,
                                                                                            x_train_normalise, y_train,
                                                                                            x_test_normalise, y_test,
                                                                                            verbose=2)

    # Apprentissage et évaluation avec nouvelles variables produites par l'ACP
    x_train_concatene_pca, x_test_concatene_pca = recuperer_donnees_avec_acp(nombre_variables, x_train_normalise,
                                                                             x_test_normalise)

    best_modele_avec_pca, score_avec_pca = run_classifiers_train_test(dictionnaire_clfs, x_train_concatene_pca, y_train,
                                                                      x_test_concatene_pca, y_test, verbose=2)

    print("Le meilleur algorithme est {} avec le score {}".format(best_modele_avec_pca, score_avec_pca))

    # Evaluation meilleur algorithme
    normalise_donnees = False
    inclure_nouvelles_variables_pca = False

    best_modele = best_modele_donnees_brut

    if score_donnees_normalisees > score_donnees_brutes and score_donnees_normalisees > score_avec_pca:
        print("Il est préférable de normaliser les données")
        normalise_donnees = True
        best_modele = best_modele_donnees_normalisees

    if score_avec_pca > score_donnees_brutes > score_donnees_normalisees:
        print("Il est préférable d'ajouter les nouvelles variables de l'ACP")
        inclure_nouvelles_variables_pca = True
        best_modele = best_modele_avec_pca

    if not normalise_donnees and not inclure_nouvelles_variables_pca:
        print("Il est préférable d'utiliser les données brut")

    # Sélection des variables
    if normalise_donnees:
        x_train_pour_selection_variables = x_train_normalise
        x_test_pour_selection_variables = x_test_normalise
    elif inclure_nouvelles_variables_pca:
        x_train_pour_selection_variables = x_train_concatene_pca
        x_test_pour_selection_variables = x_test_concatene_pca

        # On rajoute les 3 variables de l'ACP
        nom_cols = np.concatenate(("ACP 1", "ACP 2", "ACP 3", nom_cols), axis=1)
    else:
        x_train_pour_selection_variables = x_train
        x_test_pour_selection_variables = x_test

    sorted_idx, randomForest = importance_variables(x_train_pour_selection_variables, y_train, nom_cols)

    modele = dictionnaire_clfs[best_modele]

    nombre_feature_optimal = selection_nombre_optimal_variables(
        modele, x_train_pour_selection_variables, y_train, x_test_pour_selection_variables, y_test, sorted_idx)

    # Sélection meilleurs hyperparamètres
    params = params_par_clfs[best_modele]

    best_params = parametrage_classifieur(x_train_pour_selection_variables, y_train, modele, params)

    pipeline = creer_pipeline(
        normalise_donnees,
        inclure_nouvelles_variables_pca,
        True,
        nombre_feature_optimal,
        best_params)

    return sauvegarder_pipeline(pipeline, x_train, y_train, nom_pickle)


def run_classifiers_cv(
        clfs_par_nom,
        X,
        Y
):
    """
    Effectue une cross-validation sur les classifieurs passés en paramètre et compare dans un tableau
    les moyennes et écrat type de :
      – l'accuracy
      – l'AUC
      – le temps d'exécution d'un fold
      – le score final (accuracy + précision) / 2

    :param clfs_par_nom: le dictionnaire des classifieurs avec en clé le nom du modèle et en valeur l'algorithme
    :param X: les données
    :param Y: les targets à prédire des données
    :return: le nom du meilleur modèle (modèle avec score final max) et son score final.
    """
    accuracy_precision_mean_scoring = make_scorer(accuracy_precision_mean)

    cv_scores_par_nom_model = {}

    result_from_all_model = []

    nombre_fold = 10

    scoring = {
        "accuracy_precision_mean": accuracy_precision_mean_scoring,
        "accuracy": "accuracy",
        "roc_auc": "roc_auc"
    }

    kf = KFold(n_splits=nombre_fold, shuffle=True, random_state=0)
    for nom_model, clf in clfs_par_nom.items():

        resultats = cross_validate(clf, X, Y, cv=kf, scoring=scoring)

        accuracy = resultats["test_accuracy"]
        auc = resultats["test_roc_auc"]
        score_final = resultats["test_accuracy_precision_mean"]

        score_time = resultats["score_time"]

        cv_scores_par_nom_model[nom_model] = np.mean(score_final)

        result_from_all_model.append([
            accuracy.mean(),
            accuracy.std(),
            auc.mean(),
            auc.std(),
            score_final.mean(),
            score_final.std(),
            score_time.mean()
        ])

    rows = list(clfs_par_nom.keys())

    columns = [
        "Accuracy moyenne",
        "Accuracy écrat type",
        "AUC moyenne",
        "AUC écrat type",
        "Score final precision moyenne",
        "Score final precision écrat type",
        "Temps moyen par fold"
    ]

    df = pd.DataFrame(result_from_all_model, columns=columns, index=rows)

    print(df)

    best_model, score_final_precision_max = (
        max(cv_scores_par_nom_model.items(), key=lambda kv: kv[1]))

    return best_model, score_final_precision_max


def pipeline_generation_cv(
        dictionnaire_clfs,
        params_par_clfs,
        nom_fichier_donnees,
        nom_pickle
):
    """
    La fonction effectue plusieurs étapes pour trouver le meilleur modèle en utilisant la cross-validation.
    Ce dernier va être enregistré dans une pipeline puis dans un pickle.
    Les étapes sont les suivantes :
      – récupère le meilleur modèle avec les données brut en faisant une cross-validation
      – récupère le meilleur modèle avec les données normalisées en faisant une cross-validation
      – récupère le meilleur modèle avec les données de l'ACP en faisant une cross-validation
      – déterminer le meilleur modèle en fonction du type de données (brut, normalisées, avec ACP)
      – sélectionne les variables optimales
      – recherche les meilleurs paramètres pour le modèle
      – créé une pipeline
      – l'enregistre dans un pickle

    :param dictionnaire_clfs: le dictionnaire des classifieurs avec en clé le nom du modèle et en valeur l'algorithme
    :param params_par_clfs: le dictionnaire des paramètres des classifieurs avec en clé le nom du modèle et en valeur
    les paramètres de ce dernier
    :param nom_fichier_donnees: le nom du fichier de données
    :param nom_pickle: le nom du pickle pour l'enregistrement
    :return: le nom du fichier dans lequel a été enregistré le pickle
    """

    df = pd.read_csv(nom_fichier_donnees, sep=';')

    nom_cols = df.columns.tolist()

    data_numpy = df.values

    nombre_colonne = len(df.columns)
    nombre_variables = nombre_colonne - 1

    X = data_numpy[:, :nombre_variables]
    Y = data_numpy[:, -1]

    # Séparation du jeux de données en données apprentissage et test
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=1 / 2, random_state=1)

    # Apprentissage et évaluation sur données brut
    best_modele_donnees_brut, score_donnees_brutes = run_classifiers_cv(dictionnaire_clfs, x_train, y_train)

    # Apprentissage et évaluation sur données normalisées
    x_train_normalise, x_test_normalise = recuperer_donnees_normalisees(x_train, x_test)

    best_modele_donnees_normalisees, score_donnees_normalisees = run_classifiers_cv(dictionnaire_clfs,
                                                                                    x_train_normalise,
                                                                                    y_train)

    # Apprentissage et évaluation avec nouvelles variables produites par l'ACP
    x_train_concatene_pca, x_test_concatene_pca = recuperer_donnees_avec_acp(nombre_variables, x_train_normalise,
                                                                             x_test_normalise)

    best_modele_avec_pca, score_avec_pca = run_classifiers_cv(dictionnaire_clfs, x_train_concatene_pca, y_train)

    print("Le meilleur algorithme est {} avec le score {}".format(best_modele_avec_pca, score_avec_pca))

    # Evaluation meilleur algorithme
    normalise_donnees = False
    inclure_nouvelles_variables_pca = False

    best_modele = best_modele_donnees_brut

    if score_donnees_normalisees > score_donnees_brutes and score_donnees_normalisees > score_avec_pca:
        print("Il est préférable de normaliser les données")
        normalise_donnees = True
        best_modele = best_modele_donnees_normalisees

    if score_avec_pca > score_donnees_brutes > score_donnees_normalisees:
        print("Il est préférable d'ajouter les nouvelles variables de l'ACP")
        inclure_nouvelles_variables_pca = True
        best_modele = best_modele_avec_pca

    if not normalise_donnees and not inclure_nouvelles_variables_pca:
        print("Il est préférable d'utiliser les données brut")

    # Sélection des variables
    if normalise_donnees:
        x_train_pour_selection_variables = x_train_normalise
        x_test_pour_selection_variables = x_test_normalise
    elif inclure_nouvelles_variables_pca:
        x_train_pour_selection_variables = x_train_concatene_pca
        x_test_pour_selection_variables = x_test_concatene_pca
    else:
        x_train_pour_selection_variables = x_train
        x_test_pour_selection_variables = x_test

    sorted_idx, randomForest = importance_variables(x_train_pour_selection_variables, y_train, nom_cols)

    modele = dictionnaire_clfs[best_modele]

    nombre_feature_optimal = selection_nombre_optimal_variables(
        modele, x_train_pour_selection_variables, y_train, x_test_pour_selection_variables, y_test, sorted_idx)

    # Sélection meilleurs hyperparamètres
    params = params_par_clfs[best_modele]

    best_params = parametrage_classifieur(x_train_pour_selection_variables, y_train, modele, params)

    pipeline = creer_pipeline(
        normalise_donnees,
        inclure_nouvelles_variables_pca,
        True,
        nombre_feature_optimal,
        best_params)

    return sauvegarder_pipeline(pipeline, x_train, y_train, nom_pickle)
