# Load with: source <(forge completion bash)
_forge_complete() {
    local current="${COMP_WORDS[COMP_CWORD]}" command="${COMP_WORDS[1]}" choices
    choices='ask run chat tui sessions models profiles permissions tools jobs schedules knowledge prompts research math ml finance checkpoint backup restore migrate-legacy restore-legacy doctor inspect start stop status serve manifest schema repair benchmark benchmark-profiles completion uninstall'
    if [ "$COMP_CWORD" -gt 1 ]; then
        case "$command" in
            models) choices='list discover inspect install benchmark' ;;
            sessions) choices='list resume branch rename export --search --json' ;;
            jobs) choices='list show cancel recover submit work --once --json' ;;
            knowledge) choices='import search sources reindex --json' ;;
            prompts) choices='list inspect --json' ;;
            profiles) choices='list --json' ;;
            permissions) choices='show --session --json' ;;
            tools) choices='list --access --json' ;;
            checkpoint) choices='list diff restore --session --json' ;;
            ask|run|chat|tui|research|math) choices='--workspace --access --model --profile --session --max-steps --timeout --context --max-tokens --think --reasoning --show-thinking --hide-thinking --json' ;;
            *) choices='' ;;
        esac
    fi
    COMPREPLY=( $(compgen -W "$choices" -- "$current") )
    if [ "${#COMPREPLY[@]}" -eq 0 ]; then
        while IFS= read -r item; do COMPREPLY+=("$item"); done < <(compgen -f -- "$current")
    fi
}
complete -F _forge_complete fih forge
