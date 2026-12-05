# Load with: source <(forge completion zsh)
_forge_complete() {
    local -a commands actions
    commands=(ask run chat tui sessions models profiles permissions tools jobs schedules knowledge prompts research math ml finance checkpoint backup restore migrate-legacy restore-legacy doctor inspect start stop status serve manifest schema repair benchmark benchmark-profiles completion uninstall)
    if (( CURRENT == 2 )); then
        compadd -- $commands
        return
    fi
    case "$words[2]" in
        models) actions=(list discover inspect install benchmark) ;;
        sessions) actions=(list resume branch rename export --search --json) ;;
        jobs) actions=(list show cancel recover submit work --once --json) ;;
        knowledge) actions=(import search sources reindex --json) ;;
        prompts) actions=(list inspect --json) ;;
        checkpoint) actions=(list diff restore --session --json) ;;
        ask|run|chat|tui|research|math) actions=(--workspace --access --model --profile --session --max-steps --timeout --context --max-tokens --think --reasoning --show-thinking --hide-thinking --json) ;;
        *) actions=() ;;
    esac
    compadd -- $actions
    _files
}
(( $+functions[compdef] )) && compdef _forge_complete fih forge
