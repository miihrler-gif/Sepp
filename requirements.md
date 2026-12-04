# Projekt-Anforderungen: RAG-Assistent & Builder-Agent

## 1. Architektur & Trennung (UI / Backend / Agent)
- **Getrenntes Frontend (UI):** Die Benutzeroberfläche läuft als eigenständige Oberfläche (z. B. Browser-UI) mit Chat-Fenster und Konfigurationsbereich. Sie enthält keine direkte Geschäftslogik für Embedding, Indexierung oder Kommandozeilen-Ausführung, sondern kommuniziert über definierte API-Endpunkte mit dem Backend.
- **Backend:** Verwaltet Konfiguration, Dokument-Indexierung, Retrieval (`search`), LLM-Anfragen sowie kontrollierte Builder-/Kommandozeilen-Aktionen.
- **Trennung von Live-Betrieb und Code-Bau:** Änderungen an Code-Dateien dürfen nicht unkontrolliert den laufenden Serverprozess zerschießen. Neue Builds oder Tests sollen in einem isolierten Arbeitsbereich / Git-Branch oder mit sauberem Rollback bei Fehlern laufen.

## 2. Chat-Fenster & RAG-Verhalten
- **Chat-Verlauf:** Nutzer können Fragen senden (inkl. Mehrzeiligkeit und Gesprächshistorie) und erhalten strukturierte Antworten im Chat-Fenster.
- **Quellen & Transparenz:** Bei Dokumentfragen stützt sich das System auf indexierte Ausschnitte, nennt Quellen erkennbar und macht transparent, wenn Informationen in den Dokumenten fehlen.
- **Fehlerbehandlung:** Fehler aus Konfiguration, Index oder LLM-API werden als verständliche Fehlermeldung angezeigt statt als stiller Abbruch.

## 3. Kommandozeilen-Zugriff ("etwas bauen können")
- **Befehlsausführung:** Das Backend bzw. der Builder-Agent kann Kommandozeilen-Befehle (z. B. `python`, `pytest`, `pip`, Build- oder Skript-Befehle) ausführen und erfasst `stdout`, `stderr` sowie den Exit-Code.
- **Arbeitsverzeichnis & Timeout:** Jeder Befehl läuft in einem definierten Arbeitsverzeichnis (`cwd`) mit einem klaren Timeout, damit hängende Prozesse den Ablauf nicht blockieren.
- **Sicherheits- & Kontrollgrenzen:**
  - Keine unkontrollierte Ausführung destruktiver Systembefehle ohne Prüfung/Freigabe.
  - Sensible Werte (API-Schlüssel, Tokens) dürfen nicht in Logs, Fehlermeldungen oder UI-Antworten im Klartext erscheinen.
  - Der Supervisor prüft jede Änderung und jedes Kommandozeilen-Ergebnis gegen diese Anforderungen bevor ein Stand als `PASS` gilt.

## 4. Verlässlichkeit & Testbarkeit
- **Deterministische Prüfungen vor Freigabe:** Code-Änderungen gelten erst dann als gültig, wenn Syntax-/Lint-Checks und relevante Tests erfolgreich durchlaufen.
- **Rücksetzbarkeit:** Schlägt ein Build- oder Supervisor-Durchlauf fehl, lässt sich der Zustand sauber auf den letzten funktionierenden Stand zurücksetzen.