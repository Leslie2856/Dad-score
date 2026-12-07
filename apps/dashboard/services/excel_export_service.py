"""
Génère un fichier Excel (.xlsx) à partir du résultat d'une détection d'anomalies
sur un Marche (résumé, anomalies détaillées, soumissions par lot).
"""
import io
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

HEADER_FILL = PatternFill(start_color="2C3E6B", end_color="2C3E6B", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)


def _style_header(ws, row=1):
    for cell in ws[row]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")


def build_excel_report(marche, anomalies_result: dict) -> bytes:
    wb = Workbook()

    # --- Feuille 1 : Résumé ---
    ws1 = wb.active
    ws1.title = "Résumé"
    ws1.append(["Champ", "Valeur"])
    _style_header(ws1)
    ws1.append(["Référence", marche.reference])
    ws1.append(["Entité", marche.entite])
    ws1.append(["Objet", marche.objet])
    ws1.append(["Procédure", marche.type_procedure])
    ws1.append(["Financement", marche.financement or ""])
    ws1.append(["Nombre de plis", marche.nombre_plis or ""])
    ws1.append(["Score anomalies (0-100)", anomalies_result.get("score", "")])
    ws1.append(["Résumé", anomalies_result.get("resume", "")])
    ws1.append(["Recommandations", anomalies_result.get("recommandations", "")])
    for col, width in zip("AB", (30, 80)):
        ws1.column_dimensions[col].width = width

    # --- Feuille 2 : Anomalies ---
    ws2 = wb.create_sheet("Anomalies")
    ws2.append(["Description", "Gravité", "Type", "Référence contexte"])
    _style_header(ws2)
    for a in anomalies_result.get("anomalies_detail", []):
        ws2.append([
            a.get("description", ""),
            a.get("gravite", ""),
            a.get("type", ""),
            a.get("reference_contexte", ""),
        ])
    for col, width in zip("ABCD", (70, 12, 15, 50)):
        ws2.column_dimensions[col].width = width

    # --- Feuille 3 : Soumissions (issues de la base, par lot) ---
    ws3 = wb.create_sheet("Soumissions")
    ws3.append(["Lot", "Soumissionnaire", "Statut", "Attributaire", "Rang", "Montant min (FCFA)", "Montant max (FCFA)", "Observation"])
    _style_header(ws3)
    for lot in marche.lots.all():
        for s in lot.soumissions.all():
            ws3.append([
                lot.nom_lot,
                s.nom,
                s.statut,
                "Oui" if s.est_attributaire else "Non",
                s.rang or "",
                s.montant_min or "",
                s.montant_max or "",
                s.observation or "",
            ])
    for col, width in zip("ABCDEFGH", (20, 30, 15, 12, 8, 18, 18, 40)):
        ws3.column_dimensions[col].width = width

    buffer = io.BytesIO()
    wb.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()