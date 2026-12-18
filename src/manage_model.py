import sys

from src.model_registry import activate_model, rollback_model, get_active_version

if len(sys.argv) < 2:
    print("Использование: python -m src.manage_model activate v2")
    print("Или: python -m src.manage_model rollback")
    sys.exit(1)

command = sys.argv[1]

if command == "activate" and len(sys.argv) == 3:
    activate_model(sys.argv[2])
elif command == "rollback":
    rollback_model()
else:
    print("Неизвестная команда.")

print("Текущая версия:", get_active_version())