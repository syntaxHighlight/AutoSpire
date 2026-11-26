using System.Reflection.Metadata.Ecma335;
using System.Text.Json;
using System.Text.RegularExpressions;
using ICSharpCode.Decompiler;
using ICSharpCode.Decompiler.CSharp;
using ICSharpCode.Decompiler.CSharp.Syntax;
using Mono.Cecil;
using Mono.Cecil.Cil;

var blockedCombat = args is [_, "--blocked-combat"];
using var module = ModuleDefinition.ReadModule(blockedCombat ? args[0] : args.Single());
if (blockedCombat)
{
    BlockedCombatIndex.Write(module);
    return;
}
var decompiler = new CSharpDecompiler(args[0], new DecompilerSettings { ThrowOnAssemblyResolveErrors = false });
var commands = new HashSet<string> { "MegaCrit.Sts2.Core.Commands.CardSelectCmd", "MegaCrit.Sts2.Core.Commands.RelicSelectCmd" };
var methods = module.Types.Where(t => commands.Contains(t.FullName)).SelectMany(t => t.Methods)
    .Select(m => new { signature = m.FullName, access = m.IsPublic ? "public" : "nonpublic", symbol = m.Name, parameters = m.Parameters.Select(p => p.Name) }).ToArray();
var sites = new List<object>();
foreach (var type in module.GetTypes())
foreach (var method in type.Methods.Where(m => m.HasBody))
{
    var callerSites = method.Body.Instructions.Where(i => i.Operand is MethodReference target && commands.Contains(target.DeclaringType.FullName)).ToArray();
    if (callerSites.Length == 0) continue;
    var owner = type;
    while (owner.DeclaringType != null) owner = owner.DeclaringType;
    var isProvider = commands.Contains(owner.FullName);
    var choices = callerSites.Where(i => ((MethodReference)i.Operand).Name.StartsWith("From")).ToArray();
    SyntaxTree? tree = null;
    if (choices.Length != 0 && !isProvider)
    {
        var kickoff = owner.Methods.FirstOrDefault(m => m.CustomAttributes.Any(a =>
            a.AttributeType.Name == "AsyncStateMachineAttribute" && a.ConstructorArguments[0].Value is TypeReference state && state.FullName == type.FullName)) ?? method;
        tree = decompiler.Decompile(MetadataTokens.EntityHandle(kickoff.MetadataToken.ToInt32()));
    }
    foreach (var instruction in callerSites)
    {
        var target = (MethodReference)instruction.Operand;
        object? parameters = null;
        if (tree != null && target.Name.StartsWith("From"))
        {
            // The fixed build has exactly one direct From* expression in each external owning method.
            // Fail closed on ambiguity rather than attributing the wrong arguments to an IL offset.
            if (choices.Length != 1) throw new InvalidDataException("Multiple selector expressions need alignment: " + method.FullName);
            var invocation = tree.Descendants.OfType<InvocationExpression>().Single(i => i.Target is MemberReferenceExpression member
                && member.MemberName == target.Name && member.Target.ToString() == target.DeclaringType.Name);
            var semantic = new SortedDictionary<string, string>();
            var prefConstructors = new List<object>();
            foreach (var (argument, index) in invocation.Arguments.Select((v, i) => (v, i)))
            {
                var named = argument as NamedArgumentExpression;
                var name = named?.Name ?? target.Parameters[index].Name;
                // Assembly reference operands have no parameter names. Resolve the definition within this module.
                if (string.IsNullOrEmpty(name)) name = target.Resolve().Parameters[index].Name;
                var expression = named?.Expression ?? argument;
                if (name is "player" or "context") continue;
                semantic.Add(name, Render(expression));
                if (name != "prefs") continue;
                var creation = expression as ObjectCreateExpression;
                if (creation == null && expression is IdentifierExpression variable)
                    creation = tree.Descendants.OfType<VariableInitializer>().Where(v => v.Name == variable.Identifier)
                        .Select(v => v.Initializer).OfType<ObjectCreateExpression>().SingleOrDefault(c => c.Type.ToString() == "CardSelectorPrefs");
                if (creation?.Type.ToString() != "CardSelectorPrefs") continue;
                var constructorArgs = creation.Arguments.Select(Render).ToArray();
                var properties = (creation.Initializer?.Elements.OfType<NamedExpression>() ?? Enumerable.Empty<NamedExpression>()).ToDictionary(v => v.Name, v => Render(v.Expression));
                // Constructor semantics are checked separately from the caller's declared operands.
                prefConstructors.Add(new {
                    prompt = constructorArgs[0], min = constructorArgs[1], max = constructorArgs.Last(),
                    manual = properties.GetValueOrDefault("RequireManualConfirmation") ?? "ctor",
                    cancel = properties.GetValueOrDefault("Cancelable") ?? "false",
                    display = properties.Where(kv => kv.Key is not ("RequireManualConfirmation" or "Cancelable")).ToDictionary()
                });
                semantic.Remove(name);
            }
            bool found = false;
            var suffix = new List<string>();
            void Visit(AstNode node)
            {
                if (node == invocation) { found = true; return; }
                foreach (var child in node.Children) Visit(child);
                if (!found || node is not InvocationExpression inv || inv.Target is not MemberReferenceExpression call) return;
                var receiver = Render(call.Target);
                if (Regex.IsMatch(receiver, @"^(\w+Cmd|\w+Factory)$")) suffix.Add(receiver + "." + call.MemberName);
            }
            Visit(tree);
            parameters = new { inputs=semantic, prefs=prefConstructors, subsequentCommandExpressions=suffix.Distinct().ToArray() };
        }
        string? skip = null;
        if (target.Name == "FromChooseACardScreen")
            skip = instruction.Previous.OpCode.Code switch { Code.Ldc_I4_0 => "false", Code.Ldc_I4_1 => "true", _ => "dynamic" };
        sites.Add(new { caller=method.FullName, owner=owner.FullName, il=instruction.Offset, opcode=instruction.OpCode.Name, target=target.FullName, canSkip=skip, parameters });
    }
}
Console.WriteLine(JsonSerializer.Serialize(new { mvid=module.Mvid, methods, sites }));

static string Render(AstNode node) => Regex.Replace(node.ToString(), @"\s+", " ").Trim().Replace(" (","(").Replace(" [","[");
